package main

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/pem"
	"errors"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"golang.org/x/crypto/ssh"
)

// The 36 base64 characters that every ssh-mldsa44-ed25519 key starts with.
const mldsaFixedHeader = "AAAAE3NzaC1tbGRzYTQ0LWVkMjU1MTkAAAVA"

// Reference keys written by OpenSSH itself; see testdata/openssh/README.md.
func readTestdata(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile("../testdata/openssh/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return strings.ReplaceAll(string(data), "\r", "")
}

// parsedKey is a private key file taken apart again.
type parsedKey struct {
	cipher, kdf   string
	salt          []byte
	rounds        int
	publicBlob    []byte
	checkint      uint32
	keyType       string
	rest          []byte // everything after the key type, still encoded
	public, seeds []byte // for ssh-mldsa44-ed25519 keys
	comment       string
}

type sshReader struct {
	b   []byte
	err error
}

func (r *sshReader) take(n int) []byte {
	if r.err != nil || n > len(r.b) {
		r.err = errors.New("truncated")
		return nil
	}
	out := r.b[:n]
	r.b = r.b[n:]
	return out
}

func (r *sshReader) u32() uint32 {
	b := r.take(4)
	if b == nil {
		return 0
	}
	return binary.BigEndian.Uint32(b)
}

func (r *sshReader) str() []byte { return r.take(int(r.u32())) }

// parseKeyFile is a deliberately independent reading of the file format.
func parseKeyFile(pemText string, passphrase []byte) (*parsedKey, error) {
	block, _ := pem.Decode([]byte(pemText))
	if block == nil || block.Type != "OPENSSH PRIVATE KEY" {
		return nil, errors.New("not an OpenSSH private key")
	}
	r := &sshReader{b: block.Bytes}
	if string(r.take(15)) != "openssh-key-v1\x00" {
		return nil, errors.New("bad magic")
	}
	k := &parsedKey{cipher: string(r.str()), kdf: string(r.str())}
	options := &sshReader{b: r.str()}
	if k.kdf == "bcrypt" {
		k.salt, k.rounds = options.str(), int(options.u32())
	}
	if r.u32() != 1 {
		return nil, errors.New("expected one key")
	}
	k.publicBlob = r.str()
	secret := bytes.Clone(r.str())
	if r.err != nil || len(r.b) != 0 {
		return nil, errors.New("malformed file")
	}

	if k.cipher != "none" {
		if k.cipher != "aes256-ctr" {
			return nil, errors.New("unexpected cipher " + k.cipher)
		}
		keyAndIV, err := bcryptPBKDF(passphrase, k.salt, k.rounds, 32+aes.BlockSize)
		if err != nil {
			return nil, err
		}
		c, err := aes.NewCipher(keyAndIV[:32])
		if err != nil {
			return nil, err
		}
		cipher.NewCTR(c, keyAndIV[32:]).XORKeyStream(secret, secret)
	}
	s := &sshReader{b: secret}
	k.checkint = s.u32()
	if s.u32() != k.checkint {
		return nil, errors.New("wrong passphrase")
	}
	k.keyType = string(s.str())
	k.rest = s.b
	if k.keyType == mldsaKeyTypeName {
		k.public, k.seeds = s.str(), s.str()
		k.comment = string(s.str())
		for i, pad := range s.b {
			if int(pad) != i+1 {
				return nil, errors.New("bad padding")
			}
		}
	}
	return k, s.err
}

func keyFromParsed(t *testing.T, p *parsedKey) *compositeKey {
	t.Helper()
	if len(p.seeds) != 64 {
		t.Fatalf("seeds are %d bytes, want 64", len(p.seeds))
	}
	k, err := newCompositeKey(p.seeds[:32], p.seeds[32:])
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func randomSeed(t *testing.T) []byte {
	t.Helper()
	seed := make([]byte, 32)
	if _, err := rand.Read(seed); err != nil {
		t.Fatal(err)
	}
	return seed
}

func mldsaMatcher(t *testing.T, target string, fold bool) *matcher {
	t.Helper()
	m, err := newMatcherFor(keyMldsa44Ed25519, target, fold)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// searchedText returns the searched characters of a public key line.
func searchedText(t *testing.T, line string) string {
	t.Helper()
	prefix := mldsaKeyTypeName + " " + mldsaFixedHeader
	if !strings.HasPrefix(line, prefix) {
		t.Fatalf("unexpected line %s", line)
	}
	return line[len(prefix):][:mldsaSearchableLen]
}

// From the seeds in OpenSSH's own key files this tool must derive the same
// public keys and fingerprints and write the same files.
func TestReproducesOpenSSHKeyFiles(t *testing.T) {
	for _, name := range []string{"mldsa44_ed25519_1", "mldsa44_ed25519_2"} {
		private := readTestdata(t, name)
		p, err := parseKeyFile(private, nil)
		if err != nil {
			t.Fatal(err)
		}
		if p.cipher != "none" || p.kdf != "none" || p.keyType != mldsaKeyTypeName {
			t.Fatalf("%s: unexpected header %q %q %q", name, p.cipher, p.kdf, p.keyType)
		}
		k := keyFromParsed(t, p)
		if !bytes.Equal(k.public, p.public) {
			t.Errorf("%s: public key from the seeds differs", name)
		}
		if !bytes.Equal(k.publicBlob(), p.publicBlob) {
			t.Errorf("%s: public blob differs", name)
		}
		fields := strings.Fields(readTestdata(t, name+".pub"))
		if got, want := string(k.publicLine()), fields[0]+" "+fields[1]+"\n"; got != want {
			t.Errorf("%s: public line differs", name)
		}
		if got, want := k.fingerprint(), strings.TrimSpace(readTestdata(t, name+".fp")); got != want {
			t.Errorf("%s: fingerprint %s, want %s", name, got, want)
		}
		ours, err := k.privatePEM(p.checkint, p.comment, nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		if string(ours) != private {
			t.Errorf("%s: private key file differs from OpenSSH's", name)
		}
	}
}

func TestReadsAndReproducesOpenSSHEncryptedKey(t *testing.T) {
	passphrase := []byte(strings.TrimSpace(readTestdata(t, "pw")))
	plain, err := parseKeyFile(readTestdata(t, "mldsa44_ed25519_1"), nil)
	if err != nil {
		t.Fatal(err)
	}
	encryptedText := readTestdata(t, "mldsa44_ed25519_1_pw")
	enc, err := parseKeyFile(encryptedText, passphrase)
	if err != nil {
		t.Fatal(err)
	}
	if enc.cipher != "aes256-ctr" || enc.kdf != "bcrypt" {
		t.Fatalf("unexpected protection %q %q", enc.cipher, enc.kdf)
	}
	if !bytes.Equal(enc.seeds, plain.seeds) || !bytes.Equal(enc.public, plain.public) {
		t.Fatal("decrypted key differs from the unencrypted one")
	}
	if _, err := parseKeyFile(encryptedText, []byte("wrong")); err == nil {
		t.Fatal("a wrong passphrase was accepted")
	}

	// With OpenSSH's salt, rounds and check number, the same bytes.
	ours, err := keyFromParsed(t, plain).privatePEM(enc.checkint, enc.comment, passphrase, enc.salt, enc.rounds)
	if err != nil {
		t.Fatal(err)
	}
	if string(ours) != encryptedText {
		t.Error("encrypted private key file differs from OpenSSH's")
	}
}

// bcryptPBKDF must agree with golang.org/x/crypto/ssh, which uses it to
// encrypt Ed25519 keys.
func TestBcryptPBKDFAgreesWithXCrypto(t *testing.T) {
	_, priv, _ := ed25519.GenerateKey(rand.Reader)
	block, err := ssh.MarshalPrivateKeyWithPassphrase(priv, "", []byte("correct horse"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := parseKeyFile(string(pem.EncodeToMemory(block)), []byte("correct horse"))
	if err != nil {
		t.Fatal(err)
	}
	if p.keyType != "ssh-ed25519" {
		t.Fatalf("key type %q", p.keyType)
	}
	// ssh-ed25519: string public key, string private key (seed, public key).
	r := &sshReader{b: p.rest}
	r.str()
	if !bytes.Equal(r.str(), priv) {
		t.Fatal("decrypted Ed25519 key differs")
	}
}

func TestCompositeMarshalRoundTrip(t *testing.T) {
	k, err := newCompositeKey(randomSeed(t), randomSeed(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, passphrase := range [][]byte{nil, []byte("correct horse")} {
		privPEM, pubLine, fp, err := k.marshal(passphrase)
		if err != nil {
			t.Fatal(err)
		}
		line := string(pubLine)
		if !strings.HasPrefix(line, mldsaKeyTypeName+" "+mldsaFixedHeader) || !strings.HasSuffix(line, "\n") {
			t.Errorf("unexpected public line %.80s", line)
		}
		if got, want := len(strings.TrimSpace(line)), len(mldsaKeyTypeName)+1+1828; got != want {
			t.Errorf("public line is %d characters, want %d", got, want)
		}
		if !strings.HasPrefix(fp, "SHA256:") {
			t.Errorf("unexpected fingerprint %s", fp)
		}
		for _, l := range strings.Split(string(privPEM), "\n") {
			if len(l) > 70 {
				t.Errorf("line of %d characters in the private key file", len(l))
			}
		}
		p, err := parseKeyFile(string(privPEM), passphrase)
		if err != nil {
			t.Fatal(err)
		}
		if (p.cipher != "none") != (passphrase != nil) {
			t.Errorf("cipher %q with passphrase %q", p.cipher, passphrase)
		}
		if !bytes.Equal(p.seeds[:32], k.mldsaSeed[:]) || !bytes.Equal(p.seeds[32:], k.ed25519Seed[:]) {
			t.Error("seeds differ after the round trip")
		}
		if !bytes.Equal(p.public, k.public) || p.comment != "" {
			t.Error("public key or comment differ after the round trip")
		}
		if passphrase != nil {
			if _, err := parseKeyFile(string(privPEM), []byte("wrong")); err == nil {
				t.Error("a wrong passphrase was accepted")
			}
		}
	}
}

func TestFastRhoMatchesRealKeyGeneration(t *testing.T) {
	seeds := [][]byte{make([]byte, 32), bytes.Repeat([]byte{0xff}, 32)}
	for _, name := range []string{"mldsa44_ed25519_1", "mldsa44_ed25519_2"} {
		p, err := parseKeyFile(readTestdata(t, name), nil)
		if err != nil {
			t.Fatal(err)
		}
		seeds = append(seeds, p.seeds[:32])
	}
	for i := 0; i < 64; i++ {
		seeds = append(seeds, randomSeed(t))
	}
	h := newRhoHasher()
	for _, seed := range seeds {
		k, err := newCompositeKey(seed, bytes.Repeat([]byte{7}, 32))
		if err != nil {
			t.Fatal(err)
		}
		var rho [32]byte
		h.rho(&rho, seed)
		if rho != *k.rho() {
			t.Fatalf("fast rho differs for seed %x", seed)
		}
	}
}

func TestMatchRhoAgreesWithPublicKeyLine(t *testing.T) {
	for i := 0; i < 50; i++ {
		k, err := newCompositeKey(randomSeed(t), randomSeed(t))
		if err != nil {
			t.Fatal(err)
		}
		line := string(k.publicLine())
		text := searchedText(t, line)
		for _, n := range []int{1, 3, 6, mldsaSearchableLen} {
			for _, off := range []int{0, 10, mldsaSearchableLen - n} {
				if off+n > mldsaSearchableLen {
					continue
				}
				target := text[off : off+n]
				if !mldsaMatcher(t, target, false).matchRho(k.rho()) {
					t.Fatalf("%q not found in %s", target, text)
				}
				if !mldsaMatcher(t, strings.ToUpper(target), true).matchRho(k.rho()) {
					t.Fatalf("%q not found case-insensitively in %s", target, text)
				}
			}
		}
		// Neither the fixed header nor the text after the searched part may
		// count as a match.
		if mldsaMatcher(t, mldsaFixedHeader[:20], false).matchRho(k.rho()) {
			t.Fatal("matched the fixed header")
		}
		after := line[len(mldsaKeyTypeName)+1+len(mldsaFixedHeader)+40:][:12]
		if mldsaMatcher(t, after, false).matchRho(k.rho()) {
			t.Fatal("matched text beyond the searched part")
		}
	}
}

func TestMatchRhoAgreesWithPlainTextSearch(t *testing.T) {
	for _, target := range []string{"A", "b", "Zz", "a0", "9+", "/A", "+", "/"} {
		for _, fold := range []bool{false, true} {
			m := mldsaMatcher(t, target, fold)
			for i := 0; i < 300; i++ {
				var rho [32]byte
				copy(rho[:], randomSeed(t))
				text := base64.StdEncoding.EncodeToString(append(rho[:], 0))[:mldsaSearchableLen]
				want := strings.Contains(text, target)
				if fold {
					want = strings.Contains(strings.ToLower(text), strings.ToLower(target))
				}
				if got := m.matchRho(&rho); got != want {
					t.Fatalf("%q in %s (fold %v): got %v", target, text, fold, got)
				}
			}
		}
	}
}

func TestMldsaTargetLength(t *testing.T) {
	if _, err := newMatcherFor(keyMldsa44Ed25519, strings.Repeat("a", 42), false); err != nil {
		t.Error(err)
	}
	if _, err := newMatcherFor(keyMldsa44Ed25519, strings.Repeat("a", 43), false); err == nil {
		t.Error("a 43 character target was accepted")
	}
	if _, err := newMatcherFor(keyEd25519, strings.Repeat("a", 43), false); err != nil {
		t.Error(err)
	}
}

func TestSearchMldsaFindsValidKey(t *testing.T) {
	m := mldsaMatcher(t, "abc", true)
	var total atomic.Uint64
	var stop atomic.Bool
	results := make(chan result, 1)
	searchMldsa(m, &total, &stop, results)
	res := <-results
	if res.err != nil {
		t.Fatal(res.err)
	}
	text := searchedText(t, string(res.composite.publicLine()))
	if !strings.Contains(strings.ToLower(text), "abc") {
		t.Errorf("%s does not contain the target", text)
	}
	if total.Load() == 0 {
		t.Error("no attempts were counted")
	}
	// The two halves must not share key material.
	if res.composite.mldsaSeed == res.composite.ed25519Seed {
		t.Error("both halves use the same seed")
	}
}

func TestFinishCompositeRejectsSeedThatDoesNotMatch(t *testing.T) {
	seed := randomSeed(t)
	var rho [32]byte
	newRhoHasher().rho(&rho, seed)
	text := base64.StdEncoding.EncodeToString(append(rho[:], 0))
	if _, err := finishComposite(mldsaMatcher(t, text[5:9], false), seed); err != nil {
		t.Error(err)
	}
	if _, err := finishComposite(mldsaMatcher(t, strings.Repeat("z", 30), false), seed); err == nil {
		t.Error("a seed without the target was accepted")
	}
}

func TestParseArgsKeyType(t *testing.T) {
	o, err := parseArgs([]string{"hello"})
	if err != nil || o.keyType != keyEd25519 || o.output != "id_ed25519" {
		t.Errorf("default: %+v, %v", o, err)
	}
	o, err = parseArgs([]string{"-t", "mldsa44-ed25519", "hello"})
	if err != nil || o.keyType != keyMldsa44Ed25519 || o.output != "id_mldsa44_ed25519" {
		t.Errorf("-t mldsa44-ed25519: %+v, %v", o, err)
	}
	o, err = parseArgs([]string{"--type", "mldsa44-ed25519", "-o", "mykey", "hello"})
	if err != nil || o.output != "mykey" {
		t.Errorf("--type with -o: %+v, %v", o, err)
	}
	if _, err := parseArgs([]string{"-t", "rsa", "hello"}); err == nil {
		t.Error("an unknown key type was accepted")
	}
	if _, err := parseArgs([]string{"-o", "", "hello"}); err == nil {
		t.Error("an empty output path was accepted")
	}
}

func BenchmarkSearchMldsa(b *testing.B) {
	m, _ := newMatcherFor(keyMldsa44Ed25519, "zzzzzzzzzzzz", false)
	h := newRhoHasher()
	seed := make([]byte, 32)
	var rho [32]byte
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		seed[i&31]++
		h.rho(&rho, seed)
		m.matchRho(&rho)
	}
}
