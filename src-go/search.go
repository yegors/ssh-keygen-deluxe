package main

import (
	"bytes"
	"errors"
	"fmt"

	"filippo.io/mldsa"
)

const (
	// batchSize is the number of seeds drawn from the operating system per
	// request.
	batchSize = 256

	// A public key blob of either key type is a fixed header, which encodes
	// to a whole number of base64 characters that never change, and then the
	// ML-DSA public key. That key starts with its 32 byte public seed "rho",
	// which is a plain hash of the private seed; those 256 bits fill the next
	// 42 characters completely. Only these 42 characters are searched:
	// everything after them needs a full ML-DSA key generation, which is far
	// slower than one hash.
	searchableLen = 42

	base64Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)

// keyType is the kind of key to generate. Both kinds are post-quantum
// hybrids: an ML-DSA key and a classical key that must both sign.
type keyType int

const (
	// keyMldsa87P384 is the hybrid of OpenSSH 10.7: ML-DSA-87 plus ECDSA on
	// NIST P-384. It is the default.
	keyMldsa87P384 keyType = iota
	// keyMldsa44Ed25519 is the hybrid of OpenSSH 10.6: ML-DSA-44 plus
	// Ed25519.
	keyMldsa44Ed25519
)

// parseKeyType parses the name as given to ssh-keygen -t.
func parseKeyType(name string) (keyType, error) {
	switch name {
	case "mldsa87-p384":
		return keyMldsa87P384, nil
	case "mldsa44-ed25519":
		return keyMldsa44Ed25519, nil
	case "ed25519":
		return 0, errors.New("ed25519 keys are no longer generated: 256-bit elliptic curves are being phased out. Use mldsa87-p384 (OpenSSH 10.7 or newer) or mldsa44-ed25519 (OpenSSH 10.6 or newer)")
	}
	return 0, fmt.Errorf("unknown key type %q (possible values: mldsa87-p384, mldsa44-ed25519)", name)
}

func (k keyType) String() string {
	if k == keyMldsa44Ed25519 {
		return "mldsa44-ed25519"
	}
	return "mldsa87-p384"
}

// sshName is the name of the key type in the SSH protocol and in key files.
func (k keyType) sshName() string {
	return "ssh-" + k.String()
}

// defaultOutput is the private key file name ssh-keygen would pick.
func (k keyType) defaultOutput() string {
	if k == keyMldsa44Ed25519 {
		return "id_mldsa44_ed25519"
	}
	return "id_mldsa87_p384"
}

// minOpenSSH is the first OpenSSH release that accepts the key type.
func (k keyType) minOpenSSH() string {
	if k == keyMldsa44Ed25519 {
		return "10.6"
	}
	return "10.7"
}

// fixedHeader is the base64 text that every public key of the type starts
// with: the key type name and the length of what follows. The searched
// characters come right after it.
func (k keyType) fixedHeader() string {
	if k == keyMldsa44Ed25519 {
		return "AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA"
	}
	return "AAAAEHNzaC1tbGRzYTg3LXAzODQAAAqF"
}

// mldsaParams is the ML-DSA parameter set of the key type.
func (k keyType) mldsaParams() mldsa.Parameters {
	if k == keyMldsa44Ed25519 {
		return mldsa.MLDSA44()
	}
	return mldsa.MLDSA87()
}

// matrixDimensions returns k and l of the ML-DSA parameter set, the two bytes
// hashed after the seed (FIPS 204, Algorithm 6, line 1).
func (k keyType) matrixDimensions() (rows, columns byte) {
	if k == keyMldsa44Ed25519 {
		return 4, 4
	}
	return 8, 7
}

// matcher tests whether the searched part of an OpenSSH public key contains
// the target string.
type matcher struct {
	needle  []byte
	fold    bool
	keyType keyType
	// masks has one entry per target character: bit v is set when the base64
	// digit with value v is acceptable there (two bits for a letter in a
	// case-insensitive search).
	masks []uint64
}

func newMatcher(kt keyType, target string, caseInsensitive bool) (*matcher, error) {
	if target == "" {
		return nil, errors.New("target sequence cannot be empty")
	}
	if len(target) > searchableLen {
		return nil, fmt.Errorf("target is %d characters, but only the first %d characters after the fixed header are searched", len(target), searchableLen)
	}
	for _, c := range []byte(target) {
		if bytes.IndexByte([]byte(base64Alphabet), c) < 0 {
			return nil, fmt.Errorf("target contains %q, which can never appear in a public key (allowed: A-Z a-z 0-9 + /)", string(rune(c)))
		}
	}
	needle := []byte(target)
	if caseInsensitive {
		needle = bytes.ToLower(needle)
	}
	masks := make([]uint64, len(needle))
	for i, c := range needle {
		masks[i] = 1 << uint(bytes.IndexByte([]byte(base64Alphabet), c))
		if caseInsensitive && c >= 'a' && c <= 'z' {
			masks[i] |= 1 << uint(bytes.IndexByte([]byte(base64Alphabet), c-('a'-'A')))
		}
	}
	return &matcher{needle: needle, fold: caseInsensitive, keyType: kt, masks: masks}, nil
}

// matchRho reports whether the 42 characters that encode rho, the first 32
// bytes of an ML-DSA public key, contain the target. It works on base64
// digits directly: character i is bits 6i..6i+5 of rho. It does not allocate.
func (m *matcher) matchRho(rho *[32]byte) bool {
	var digits [searchableLen]byte
	for g := 0; g < 10; g++ {
		v := uint32(rho[3*g])<<16 | uint32(rho[3*g+1])<<8 | uint32(rho[3*g+2])
		digits[4*g] = byte(v >> 18)
		digits[4*g+1] = byte(v>>12) & 63
		digits[4*g+2] = byte(v>>6) & 63
		digits[4*g+3] = byte(v) & 63
	}
	// 30 bytes made 40 digits; the last two bytes hold two more.
	tail := uint32(rho[30])<<8 | uint32(rho[31])
	digits[40] = byte(tail >> 10)
	digits[41] = byte(tail>>4) & 63

	first, n := m.masks[0], len(m.masks)
positions:
	for pos := 0; pos+n <= searchableLen; pos++ {
		if first>>digits[pos]&1 == 0 {
			continue
		}
		for k := 1; k < n; k++ {
			if m.masks[k]>>digits[pos+k]&1 == 0 {
				continue positions
			}
		}
		return true
	}
	return false
}

// expectedAttempts estimates how many keys must be tried on average.
func (m *matcher) expectedAttempts() float64 {
	p := 1.0
	for _, c := range m.needle {
		if m.fold && c >= 'a' && c <= 'z' {
			p *= 2.0 / 64.0
		} else {
			p *= 1.0 / 64.0
		}
	}
	positions := float64(searchableLen - len(m.needle) + 1)
	if p*positions >= 1 {
		return 1
	}
	return 1 / (p * positions)
}

// result is what a search worker reports: a key or an error.
type result struct {
	key *compositeKey
	err error
}
