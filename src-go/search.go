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

// matcher tests whether the key-dependent part of an OpenSSH public key
// contains the target string.
type matcher struct {
	needle []byte
	fold   bool
}

func newMatcher(target string, caseInsensitive bool) (*matcher, error) {
	if target == "" {
		return nil, errors.New("target sequence cannot be empty")
	}
	if len(target) > searchableLen {
		return nil, fmt.Errorf("target is %d characters, but only %d characters of the public key depend on the key", len(target), searchableLen)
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
	return &matcher{needle: needle, fold: caseInsensitive}, nil
}

// match reports whether the public key's base64 text contains the target.
// It does not allocate.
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
	positions := float64(searchableLen - len(m.needle) + 1)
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

type result struct {
	priv ed25519.PrivateKey
	err  error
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
