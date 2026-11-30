package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"
)

// The batched derivation must agree with the standard library for every seed.
func TestDeriveMatchesStdlib(t *testing.T) {
	b := new(batch)
	for round := 0; round < 16; round++ {
		if err := b.fill(); err != nil {
			t.Fatal(err)
		}
		b.derive()
		for i := 0; i < batchSize; i++ {
			want := ed25519.NewKeyFromSeed(b.seed(i)).Public().(ed25519.PublicKey)
			if !bytes.Equal(want, b.pub(i)) {
				t.Fatalf("round %d key %d: derived %x, want %x", round, i, b.pub(i), want)
			}
		}
	}
}

// RFC 8032 section 7.1, test 1.
func TestDeriveKnownVector(t *testing.T) {
	seed, _ := hex.DecodeString("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
	want, _ := hex.DecodeString("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
	b := new(batch)
	for i := 0; i < batchSize; i++ {
		copy(b.seed(i), seed)
	}
	b.derive()
	for _, i := range []int{0, 1, batchSize - 1} {
		if !bytes.Equal(b.pub(i), want) {
			t.Fatalf("key %d: got %x", i, b.pub(i))
		}
	}
}

func TestNewMatcherValidation(t *testing.T) {
	for _, bad := range []string{"", "ssh-ed25519", "a b", "abc=", "héllo", strings.Repeat("a", 44)} {
		if _, err := newMatcher(bad, false); err == nil {
			t.Errorf("target %q was accepted", bad)
		}
	}
	for _, good := range []string{"a", "Yeg", "a+/9", strings.Repeat("a", 43)} {
		if _, err := newMatcher(good, false); err != nil {
			t.Errorf("target %q was rejected: %v", good, err)
		}
	}
}

// match must agree with a plain search of the real authorized_keys line.
func TestMatchAgreesWithAuthorizedKey(t *testing.T) {
	const fixedPrefix = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI"
	for i := 0; i < 200; i++ {
		pub, _, _ := ed25519.GenerateKey(rand.Reader)
		sshPub, _ := ssh.NewPublicKey(pub)
		line := strings.TrimSpace(string(ssh.MarshalAuthorizedKey(sshPub)))
		if !strings.HasPrefix(line, fixedPrefix) {
			t.Fatalf("unexpected key line %q", line)
		}
		variable := line[len(fixedPrefix):]
		if len(variable) != searchableLen {
			t.Fatalf("variable part is %d characters, want %d", len(variable), searchableLen)
		}

		for _, n := range []int{1, 3, 6} {
			for _, off := range []int{0, 10, searchableLen - n} {
				target := variable[off : off+n]
				m, err := newMatcher(target, false)
				if err != nil {
					t.Fatal(err)
				}
				if !m.match(pub) {
					t.Fatalf("%q not found in %q", target, variable)
				}
				ci, _ := newMatcher(strings.ToUpper(target), true)
				if !ci.match(pub) {
					t.Fatalf("case-insensitive %q not found in %q", target, variable)
				}
			}
		}
		// The fixed prefix must not count as a match.
		m, _ := newMatcher("AAAAC3NzaC1lZDI1NTE5AAAAI", false)
		if m.match(pub) {
			t.Fatal("matched the fixed header")
		}
	}
}

func TestSearchFindsValidKey(t *testing.T) {
	m, _ := newMatcher("ab", true)
	var total atomic.Uint64
	var stop atomic.Bool
	results := make(chan result, 1)
	search(m, &total, &stop, results)
	res := <-results
	if res.err != nil {
		t.Fatal(res.err)
	}
	sshPub, _ := ssh.NewPublicKey(res.priv.Public())
	line := string(ssh.MarshalAuthorizedKey(sshPub))
	if !strings.Contains(strings.ToLower(line[len("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI"):]), "ab") {
		t.Fatalf("key %q does not contain target", line)
	}
	msg := []byte("hello")
	if !ed25519.Verify(res.priv.Public().(ed25519.PublicKey), msg, ed25519.Sign(res.priv, msg)) {
		t.Fatal("generated key does not sign correctly")
	}
	if total.Load() == 0 {
		t.Fatal("attempts were not counted")
	}
}

func TestMarshalKeyPairRoundTrip(t *testing.T) {
	_, priv, _ := ed25519.GenerateKey(rand.Reader)

	plainPEM, pubLine, fp, err := marshalKeyPair(priv, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.HasSuffix(pubLine, []byte("\n")) {
		t.Error("public key line has no trailing newline")
	}
	if !strings.HasPrefix(fp, "SHA256:") {
		t.Errorf("unexpected fingerprint %q", fp)
	}
	parsed, err := ssh.ParseRawPrivateKey(plainPEM)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(*parsed.(*ed25519.PrivateKey), priv) {
		t.Error("unencrypted key did not round-trip")
	}

	encPEM, _, _, err := marshalKeyPair(priv, []byte("correct horse"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ssh.ParseRawPrivateKey(encPEM); err == nil {
		t.Error("encrypted key parsed without a passphrase")
	}
	if _, err := ssh.ParseRawPrivateKeyWithPassphrase(encPEM, []byte("wrong")); err == nil {
		t.Error("encrypted key parsed with the wrong passphrase")
	}
	parsed, err = ssh.ParseRawPrivateKeyWithPassphrase(encPEM, []byte("correct horse"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(*parsed.(*ed25519.PrivateKey), priv) {
		t.Error("encrypted key did not round-trip")
	}
}

func TestSaveKeyPairRefusesOverwrite(t *testing.T) {
	dir := t.TempDir()
	priv, pub := filepath.Join(dir, "key"), filepath.Join(dir, "key.pub")

	if err := checkNotExists(priv, pub); err != nil {
		t.Fatal(err)
	}
	if err := saveKeyPair(priv, pub, []byte("PRIVATE-1"), []byte("PUBLIC-1\n"), false); err != nil {
		t.Fatal(err)
	}
	if err := checkNotExists(priv, pub); err == nil {
		t.Error("checkNotExists did not notice the existing key")
	}
	if err := saveKeyPair(priv, pub, []byte("PRIVATE-2"), []byte("PUBLIC-2\n"), false); err == nil {
		t.Fatal("existing key was overwritten without -f")
	}
	if got, _ := os.ReadFile(priv); string(got) != "PRIVATE-1" {
		t.Fatalf("private key changed to %q", got)
	}

	if err := saveKeyPair(priv, pub, []byte("PRIVATE-3"), []byte("PUBLIC-3\n"), true); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(priv); string(got) != "PRIVATE-3" {
		t.Fatalf("forced write left %q", got)
	}
	if got, _ := os.ReadFile(pub); string(got) != "PUBLIC-3\n" {
		t.Fatalf("forced write left public %q", got)
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 2 {
		t.Errorf("temporary files left behind: %v", entries)
	}
}

func TestPrivateKeyFileMode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("mode bits do not apply on Windows; see TestPrivateKeyACL")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "key")

	// A pre-existing world-readable file must not pass its mode on.
	if err := os.WriteFile(path, []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeKeyFile(path, []byte("new"), true, true); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("private key mode is %o, want 600", info.Mode().Perm())
	}
}

func TestCleanPipedPassphrase(t *testing.T) {
	for in, want := range map[string]string{
		"secret\n":            "secret",
		"secret\r\n":          "secret",
		"secret":              "secret",
		"\ufeffsecret\r\n":    "secret", // Windows PowerShell 5.1 pipe
		"  spaced  \n":        "  spaced  ",
		"inner\ufeffmark\r\n": "inner\ufeffmark",
	} {
		if got := cleanPipedPassphrase(in); got != want {
			t.Errorf("cleanPipedPassphrase(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestFormatDuration(t *testing.T) {
	for _, c := range []struct {
		seconds float64
		want    string
	}{
		{0, "0s"}, {45, "45s"}, {233, "3m53s"}, {7510, "2h05m10s"},
		{466560, "5.4 days"}, {37869120, "1.2 years"}, {math.Inf(1), "forever"},
	} {
		if got := formatDuration(c.seconds); got != c.want {
			t.Errorf("formatDuration(%v) = %q, want %q", c.seconds, got, c.want)
		}
	}
}

func TestProgressLine(t *testing.T) {
	got := progressLine(60674539520, 260218423, 259811816, 233*time.Second, 1.189e11)
	want := "Attempts: 60674539520 | Rate: 260.2M/s | Avg: 259.8M/s | Elapsed: 3m53s | ETA: ~7m38s avg (40% chance by now)"
	if got != want {
		t.Errorf("progressLine:\n got %s\nwant %s", got, want)
	}
}

func TestParseArgs(t *testing.T) {
	o, err := parseArgs([]string{"--ci", "-f", "-o", "mykey", "-j", "3", "hello"})
	if err != nil {
		t.Fatal(err)
	}
	if !o.caseInsensitive || !o.force || o.output != "mykey" || o.workers != 3 || o.target != "hello" {
		t.Fatalf("unexpected options %+v", o)
	}
	if _, err := parseArgs([]string{}); err == nil {
		t.Error("missing target accepted")
	}
	if _, err := parseArgs([]string{"-j", "0", "x"}); err == nil {
		t.Error("zero threads accepted")
	}
}

func BenchmarkSearch(b *testing.B) {
	m, _ := newMatcher("zzzzzzzzzzzz", false)
	b.ReportAllocs()
	b.RunParallel(func(pb *testing.PB) {
		w := new(batch)
		i := batchSize
		for pb.Next() {
			if i == batchSize {
				w.fill()
				w.derive()
				i = 0
			}
			m.match(w.pub(i))
			i++
		}
	})
}
