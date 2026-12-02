package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha512"
	"encoding/base64"
	"errors"
	"fmt"
	"sync/atomic"

	"filippo.io/edwards25519"
	"filippo.io/edwards25519/field"
)

const (
	// batchSize is the number of candidate keys derived per round. One field
	// inversion is shared across the whole batch (Montgomery's trick).
	batchSize = 256

	// An OpenSSH ed25519 public key blob is 19 fixed header bytes followed by
	// the 32 key bytes. The first 18 header bytes encode to 24 base64
	// characters that never change; the last header byte (0x20) plus the key
	// encode to 44 more. Of those 44 the first is always 'I', so only the
	// remaining 43 characters depend on the key.
	encodedLen    = 44
	searchableLen = encodedLen - 1

	base64Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)

// keyType is the kind of key to generate.
type keyType int

const (
	keyEd25519 keyType = iota
	// keyMldsa44Ed25519 is the post-quantum hybrid of OpenSSH 10.6: ML-DSA-44
	// plus Ed25519.
	keyMldsa44Ed25519
)

// parseKeyType parses the name as given to ssh-keygen -t.
func parseKeyType(name string) (keyType, error) {
	switch name {
	case "ed25519":
		return keyEd25519, nil
	case "mldsa44-ed25519":
		return keyMldsa44Ed25519, nil
	}
	return 0, fmt.Errorf("unknown key type %q (possible values: ed25519, mldsa44-ed25519)", name)
}

func (k keyType) String() string {
	if k == keyMldsa44Ed25519 {
		return "mldsa44-ed25519"
	}
	return "ed25519"
}

// defaultOutput is the private key file name ssh-keygen would pick.
func (k keyType) defaultOutput() string {
	if k == keyMldsa44Ed25519 {
		return "id_mldsa44_ed25519"
	}
	return "id_ed25519"
}

// searchableLen is how many characters of the public key text are searched.
func (k keyType) searchableLen() int {
	if k == keyMldsa44Ed25519 {
		return mldsaSearchableLen
	}
	return searchableLen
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

// newMatcher makes a matcher for Ed25519 keys.
func newMatcher(target string, caseInsensitive bool) (*matcher, error) {
	return newMatcherFor(keyEd25519, target, caseInsensitive)
}

func newMatcherFor(kt keyType, target string, caseInsensitive bool) (*matcher, error) {
	if target == "" {
		return nil, errors.New("target sequence cannot be empty")
	}
	if n := kt.searchableLen(); len(target) > n {
		if kt == keyMldsa44Ed25519 {
			return nil, fmt.Errorf("target is %d characters, but only the first %d characters after the fixed header are searched for this key type", len(target), n)
		}
		return nil, fmt.Errorf("target is %d characters, but only %d characters of the public key depend on the key", len(target), n)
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
// bytes of an ML-DSA-44 public key, contain the target. It works on base64
// digits directly: character i is bits 6i..6i+5 of rho. It does not allocate.
func (m *matcher) matchRho(rho *[32]byte) bool {
	var digits [mldsaSearchableLen]byte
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
	for pos := 0; pos+n <= mldsaSearchableLen; pos++ {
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

// match reports whether an Ed25519 public key's base64 text contains the
// target. It does not allocate.
func (m *matcher) match(pub []byte) bool {
	var raw [33]byte
	raw[0] = 0x20 // last byte of the fixed header: length prefix of the key
	copy(raw[1:], pub)
	var enc [encodedLen]byte
	base64.StdEncoding.Encode(enc[:], raw[:])
	hay := enc[1:]
	if m.fold {
		for i, c := range hay {
			if c >= 'A' && c <= 'Z' {
				hay[i] = c + ('a' - 'A')
			}
		}
	}
	return bytes.Contains(hay, m.needle)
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
	positions := float64(m.keyType.searchableLen() - len(m.needle) + 1)
	if p*positions >= 1 {
		return 1
	}
	return 1 / (p * positions)
}

// batch holds one round of candidate seeds and the public keys derived from
// them. It is reused by a worker for its whole lifetime, so the hot loop
// performs no heap allocation.
type batch struct {
	seeds [batchSize * ed25519.SeedSize]byte
	pubs  [batchSize * ed25519.PublicKeySize]byte

	x, y, z, prod [batchSize]field.Element
}

// fill draws fresh seeds from the operating system's CSPRNG. Every candidate
// gets its own independent 256-bit seed.
func (b *batch) fill() error {
	_, err := rand.Read(b.seeds[:])
	return err
}

func (b *batch) seed(i int) []byte {
	return b.seeds[i*ed25519.SeedSize : (i+1)*ed25519.SeedSize]
}

func (b *batch) pub(i int) []byte {
	return b.pubs[i*ed25519.PublicKeySize : (i+1)*ed25519.PublicKeySize]
}

// derive computes the ed25519 public key for every seed in the batch, exactly
// as RFC 8032 specifies (SHA-512, clamp, multiply the base point, encode),
// but shares a single field inversion across all of the encodings.
//
// This is only a filter: a matching candidate is re-derived with the standard
// library and compared before it is ever used (see search).
func (b *batch) derive() {
	var s edwards25519.Scalar
	var p edwards25519.Point
	for i := 0; i < batchSize; i++ {
		h := sha512.Sum512(b.seed(i))
		// SetBytesWithClamping only fails on a wrong input length.
		if _, err := s.SetBytesWithClamping(h[:32]); err != nil {
			panic(err)
		}
		p.ScalarBaseMult(&s)
		X, Y, Z, _ := p.ExtendedCoordinates()
		b.x[i].Set(X)
		b.y[i].Set(Y)
		b.z[i].Set(Z)
		if i == 0 {
			b.prod[0].Set(Z)
		} else {
			b.prod[i].Multiply(&b.prod[i-1], Z)
		}
	}

	// inv starts as 1/(z0*z1*...*zn) and is peeled back one z at a time.
	var inv, zInv, t field.Element
	inv.Invert(&b.prod[batchSize-1])
	for i := batchSize - 1; i >= 0; i-- {
		if i == 0 {
			zInv.Set(&inv)
		} else {
			zInv.Multiply(&inv, &b.prod[i-1])
			inv.Multiply(&inv, &b.z[i])
		}
		out := b.pub(i)
		t.Multiply(&b.y[i], &zInv)
		copy(out, t.Bytes())
		t.Multiply(&b.x[i], &zInv)
		out[31] |= byte(t.IsNegative() << 7)
	}
}

// result is what a search worker reports: an Ed25519 key, an
// ssh-mldsa44-ed25519 key, or an error.
type result struct {
	priv      ed25519.PrivateKey
	composite *compositeKey
	err       error
}

// search generates keys until one matches or stop is set. results must be
// buffered so that a send never blocks.
func search(m *matcher, total *atomic.Uint64, stop *atomic.Bool, results chan<- result) {
	b := new(batch)
	for !stop.Load() {
		if err := b.fill(); err != nil {
			results <- result{err: fmt.Errorf("reading system randomness: %w", err)}
			return
		}
		b.derive()
		for i := 0; i < batchSize; i++ {
			if !m.match(b.pub(i)) {
				continue
			}
			total.Add(uint64(i + 1))
			// The key that is actually kept comes from the standard library.
			priv := ed25519.NewKeyFromSeed(b.seed(i))
			if !bytes.Equal(priv[ed25519.SeedSize:], b.pub(i)) {
				results <- result{err: errors.New("internal error: fast key derivation disagrees with crypto/ed25519")}
				return
			}
			results <- result{priv: priv}
			return
		}
		total.Add(batchSize)
	}
}
