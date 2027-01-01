package main

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/ecdsa"
	"crypto/ed25519"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha512"
	"encoding/base64"
	"encoding/binary"
	"encoding/pem"
	"errors"
	"math/big"
	"os"
	"strings"
	"sync/atomic"
	"testing"

	"filippo.io/mldsa"
	"golang.org/x/crypto/ssh"
)

var keyTypes = []keyType{keyMldsa87P384, keyMldsa44Ed25519}

// referenceName is the name of OpenSSH's own test key files for a key type.
func referenceName(kt keyType) string {
	return strings.ReplaceAll(kt.String(), "-", "_")
}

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
	cipher, kdf     string
	salt            []byte
	rounds          int
	publicBlob      []byte
	checkint        uint32
	keyType         string
	rest            []byte // everything after the key type, still encoded
	public, private []byte // for the post-quantum hybrid keys
	comment         string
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
	if strings.HasPrefix(k.keyType, "ssh-mldsa") {
		k.public, k.private = s.str(), s.str()
		k.comment = string(s.str())
		for i, pad := range s.b {
			if int(pad) != i+1 {
				return nil, errors.New("bad padding")
			}
		}
	}
	return k, s.err
}

// secretsFromParsed splits the private part of a key file into the ML-DSA
// seed and the secret of the classical half, reading the P-384 scalar's mpint
// by the rules of RFC 4251 rather than with putMpint's inverse.
func secretsFromParsed(t *testing.T, kt keyType, p *parsedKey) (mldsaSeed, classical []byte) {
	t.Helper()
	if len(p.private) < 32 {
		t.Fatalf("private part is %d bytes", len(p.private))
	}
	mldsaSeed, rest := p.private[:32], p.private[32:]
	if kt == keyMldsa44Ed25519 {
		if len(rest) != 32 {
			t.Fatalf("Ed25519 seed is %d bytes, want 32", len(rest))
		}
		return mldsaSeed, rest
	}
	r := &sshReader{b: rest}
	mpint := r.str()
	if r.err != nil || len(r.b) != 0 {
		t.Fatalf("malformed P-384 private scalar")
	}
	if len(mpint) == 0 || mpint[0]&0x80 != 0 {
		t.Fatalf("P-384 private scalar is not a positive mpint: % x", mpint)
	}
	if len(mpint) > 1 && mpint[0] == 0 && mpint[1]&0x80 == 0 {
		t.Fatalf("P-384 private scalar has an unnecessary leading zero byte")
	}
	scalar := new(big.Int).SetBytes(mpint)
	return mldsaSeed, scalar.FillBytes(make([]byte, p384ScalarSize))
}

func keyFromParsed(t *testing.T, kt keyType, p *parsedKey) *compositeKey {
	t.Helper()
	seed, classical := secretsFromParsed(t, kt, p)
	k, err := newCompositeKey(kt, seed, classical)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

func randomBytes(t *testing.T, n int) []byte {
	t.Helper()
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		t.Fatal(err)
	}
	return b
}

func randomSeed(t *testing.T) []byte {
	t.Helper()
	return randomBytes(t, 32)
}

// randomKey is a key pair with fresh random secrets.
func randomKey(t *testing.T, kt keyType) *compositeKey {
	t.Helper()
	classical, err := newClassicalSecret(kt)
	if err != nil {
		t.Fatal(err)
	}
	k, err := newCompositeKey(kt, randomSeed(t), classical)
	if err != nil {
		t.Fatal(err)
	}
	return k
}

// fixedClassical is a valid classical secret that is the same every time.
func fixedClassical(kt keyType) []byte {
	if kt == keyMldsa44Ed25519 {
		return bytes.Repeat([]byte{7}, ed25519.SeedSize)
	}
	return bytes.Repeat([]byte{7}, p384ScalarSize)
}

func testMatcher(t *testing.T, kt keyType, target string, fold bool) *matcher {
	t.Helper()
	m, err := newMatcher(kt, target, fold)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// searchedText returns the searched characters of a public key line.
func searchedText(t *testing.T, kt keyType, line string) string {
	t.Helper()
	prefix := kt.sshName() + " " + kt.fixedHeader()
	if !strings.HasPrefix(line, prefix) {
		t.Fatalf("unexpected line %.100s", line)
	}
	return line[len(prefix):][:searchableLen]
}

// The fixed header is the base64 text of the key type name and of the length
// of the public key, which takes a whole number of base64 characters.
func TestFixedHeaderMatchesKeyFormat(t *testing.T) {
	for _, kt := range keyTypes {
		keyLen := kt.mldsaParams().PublicKeySize() + kt.classicalPublicLen()
		header := putString(nil, []byte(kt.sshName()))
		header = binary.BigEndian.AppendUint32(header, uint32(keyLen))
		if len(header)%3 != 0 {
			t.Errorf("%v: the header is %d bytes, so rho does not start on a base64 character", kt, len(header))
		}
		if got := base64.StdEncoding.EncodeToString(header); got != kt.fixedHeader() {
			t.Errorf("%v: fixed header %s, want %s", kt, kt.fixedHeader(), got)
		}
		line := strings.Fields(readTestdata(t, referenceName(kt)+"_1.pub"))
		if line[0] != kt.sshName() || !strings.HasPrefix(line[1], kt.fixedHeader()) {
			t.Errorf("%v: OpenSSH's key starts with %s %.40s", kt, line[0], line[1])
		}
	}
}

// From the secrets in OpenSSH's own key files this tool must derive the same
// public keys and fingerprints and write the same files.
func TestReproducesOpenSSHKeyFiles(t *testing.T) {
	for _, kt := range keyTypes {
		for _, name := range []string{referenceName(kt) + "_1", referenceName(kt) + "_2"} {
			private := readTestdata(t, name)
			p, err := parseKeyFile(private, nil)
			if err != nil {
				t.Fatal(err)
			}
			if p.cipher != "none" || p.kdf != "none" || p.keyType != kt.sshName() {
				t.Fatalf("%s: unexpected header %q %q %q", name, p.cipher, p.kdf, p.keyType)
			}
			k := keyFromParsed(t, kt, p)
			if !bytes.Equal(k.public, p.public) {
				t.Errorf("%s: public key from the secrets differs", name)
			}
			if !bytes.Equal(k.publicBlob(), p.publicBlob) {
				t.Errorf("%s: public blob differs", name)
			}
			if !bytes.Equal(k.privateBlob(), p.private) {
				t.Errorf("%s: private part differs", name)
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
}

func TestReadsAndReproducesOpenSSHEncryptedKey(t *testing.T) {
	passphrase := []byte(strings.TrimSpace(readTestdata(t, "pw")))
	for _, kt := range keyTypes {
		name := referenceName(kt) + "_1"
		plain, err := parseKeyFile(readTestdata(t, name), nil)
		if err != nil {
			t.Fatal(err)
		}
		encryptedText := readTestdata(t, name+"_pw")
		enc, err := parseKeyFile(encryptedText, passphrase)
		if err != nil {
			t.Fatal(err)
		}
		if enc.cipher != "aes256-ctr" || enc.kdf != "bcrypt" {
			t.Fatalf("%s: unexpected protection %q %q", name, enc.cipher, enc.kdf)
		}
		if !bytes.Equal(enc.private, plain.private) || !bytes.Equal(enc.public, plain.public) {
			t.Fatalf("%s: decrypted key differs from the unencrypted one", name)
		}
		if _, err := parseKeyFile(encryptedText, []byte("wrong")); err == nil {
			t.Fatalf("%s: a wrong passphrase was accepted", name)
		}

		// With OpenSSH's salt, rounds and check number, the same bytes.
		ours, err := keyFromParsed(t, kt, plain).privatePEM(enc.checkint, enc.comment, passphrase, enc.salt, enc.rounds)
		if err != nil {
			t.Fatal(err)
		}
		if string(ours) != encryptedText {
			t.Errorf("%s: encrypted private key file differs from OpenSSH's", name)
		}
	}
}

// bcryptPBKDF must agree with golang.org/x/crypto/ssh, which has its own
// copy. That package cannot write the post-quantum key types, so the file
// compared is an Ed25519 key that it encrypted.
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
	// The base64 length of the whole public key.
	publicChars := map[keyType]int{keyMldsa87P384: 3624, keyMldsa44Ed25519: 1828}
	for _, kt := range keyTypes {
		k := randomKey(t, kt)
		for _, passphrase := range [][]byte{nil, []byte("correct horse")} {
			privPEM, pubLine, fp, err := k.marshal(passphrase)
			if err != nil {
				t.Fatal(err)
			}
			line := string(pubLine)
			if !strings.HasPrefix(line, kt.sshName()+" "+kt.fixedHeader()) || !strings.HasSuffix(line, "\n") {
				t.Errorf("%v: unexpected public line %.80s", kt, line)
			}
			if got, want := len(strings.TrimSpace(line)), len(kt.sshName())+1+publicChars[kt]; got != want {
				t.Errorf("%v: public line is %d characters, want %d", kt, got, want)
			}
			if !strings.HasPrefix(fp, "SHA256:") {
				t.Errorf("%v: unexpected fingerprint %s", kt, fp)
			}
			for _, l := range strings.Split(string(privPEM), "\n") {
				if len(l) > 70 {
					t.Errorf("%v: line of %d characters in the private key file", kt, len(l))
				}
			}
			p, err := parseKeyFile(string(privPEM), passphrase)
			if err != nil {
				t.Fatal(err)
			}
			if (p.cipher != "none") != (passphrase != nil) {
				t.Errorf("%v: cipher %q with passphrase %q", kt, p.cipher, passphrase)
			}
			seed, classical := secretsFromParsed(t, kt, p)
			if !bytes.Equal(seed, k.mldsaSeed[:]) || !bytes.Equal(classical, k.classical) {
				t.Errorf("%v: secrets differ after the round trip", kt)
			}
			if !bytes.Equal(p.public, k.public) || p.comment != "" {
				t.Errorf("%v: public key or comment differ after the round trip", kt)
			}
			if passphrase != nil {
				if _, err := parseKeyFile(string(privPEM), []byte("wrong")); err == nil {
					t.Errorf("%v: a wrong passphrase was accepted", kt)
				}
			}
		}
	}
}

// Both halves of a key must work: a signature made with each secret has to
// verify under the matching part of the public key, as OpenSSH will check.
func TestBothHalvesOfAKeySign(t *testing.T) {
	message := []byte("hello")
	for _, kt := range keyTypes {
		k := randomKey(t, kt)
		mldsaLen := kt.mldsaParams().PublicKeySize()

		sk, err := mldsa.NewPrivateKey(kt.mldsaParams(), k.mldsaSeed[:])
		if err != nil {
			t.Fatal(err)
		}
		pk, err := mldsa.NewPublicKey(kt.mldsaParams(), k.public[:mldsaLen])
		if err != nil {
			t.Fatal(err)
		}
		sig, err := sk.Sign(rand.Reader, message, nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := mldsa.Verify(pk, message, sig, nil); err != nil {
			t.Errorf("%v: ML-DSA signature: %v", kt, err)
		}

		classicalPublic := k.public[mldsaLen:]
		if kt == keyMldsa44Ed25519 {
			sig := ed25519.Sign(ed25519.NewKeyFromSeed(k.classical), message)
			if !ed25519.Verify(ed25519.PublicKey(classicalPublic), message, sig) {
				t.Errorf("%v: Ed25519 signature does not verify", kt)
			}
			continue
		}
		point := (&sshReader{b: classicalPublic}).str()
		if len(point) != 97 || point[0] != 4 {
			t.Fatalf("%v: P-384 public key is not an uncompressed point", kt)
		}
		public, err := ecdsa.ParseUncompressedPublicKey(elliptic.P384(), point)
		if err != nil {
			t.Fatal(err)
		}
		private, err := ecdsa.ParseRawPrivateKey(elliptic.P384(), k.classical)
		if err != nil {
			t.Fatal(err)
		}
		digest := sha512.Sum384(message)
		ecSig, err := ecdsa.SignASN1(rand.Reader, private, digest[:])
		if err != nil {
			t.Fatal(err)
		}
		if !ecdsa.VerifyASN1(public, digest[:], ecSig) {
			t.Errorf("%v: ECDSA signature does not verify", kt)
		}
	}
}

func TestPutMpint(t *testing.T) {
	for _, c := range []struct{ value, want []byte }{
		{[]byte{0x12, 0x34}, []byte{0, 0, 0, 2, 0x12, 0x34}},
		// A set top bit would read as a negative number.
		{[]byte{0x80, 0x01}, []byte{0, 0, 0, 3, 0, 0x80, 0x01}},
		{[]byte{0xff}, []byte{0, 0, 0, 2, 0, 0xff}},
		// Leading zero bytes are not part of the number.
		{[]byte{0, 0x12, 0x34}, []byte{0, 0, 0, 2, 0x12, 0x34}},
		{[]byte{0, 0, 0x7f}, []byte{0, 0, 0, 1, 0x7f}},
		{[]byte{0, 0x80}, []byte{0, 0, 0, 2, 0, 0x80}},
		{[]byte{0, 0, 0}, []byte{0, 0, 0, 0}},
		{nil, []byte{0, 0, 0, 0}},
	} {
		if got := putMpint(nil, c.value); !bytes.Equal(got, c.want) {
			t.Errorf("putMpint(% x) = % x, want % x", c.value, got, c.want)
		}
	}
	if got := putMpint([]byte{9}, []byte{0x80}); !bytes.Equal(got, []byte{9, 0, 0, 0, 2, 0, 0x80}) {
		t.Errorf("putMpint does not append: % x", got)
	}

	// golang.org/x/crypto/ssh writes a *big.Int the same way.
	for i := 0; i < 500; i++ {
		value := randomBytes(t, p384ScalarSize)
		switch i % 4 {
		case 1:
			value[0] = 0
		case 2:
			value[0], value[1] = 0, value[1]|0x80
		case 3:
			value[0] |= 0x80
		}
		want := ssh.Marshal(struct{ N *big.Int }{new(big.Int).SetBytes(value)})
		if got := putMpint(nil, value); !bytes.Equal(got, want) {
			t.Fatalf("putMpint(% x) = % x, want % x", value, got, want)
		}
	}
}

// A P-384 scalar that starts with a zero byte, or has its top bit set, is
// stored in fewer or more than 48 bytes; the key must survive both.
func TestP384ScalarEdgeCasesRoundTrip(t *testing.T) {
	kt := keyMldsa87P384
	for _, first := range []byte{0x00, 0x7f, 0x80, 0xfe} {
		scalar := randomBytes(t, p384ScalarSize)
		scalar[0] = first
		k, err := newCompositeKey(kt, randomSeed(t), scalar)
		if err != nil {
			t.Fatal(err)
		}
		wantLen := map[byte]int{0x00: 47, 0x7f: 48, 0x80: 49, 0xfe: 49}[first]
		if first == 0 && scalar[1]&0x80 != 0 {
			wantLen = 48
		}
		if got := len(k.privateBlob()); got != 32+4+wantLen {
			t.Errorf("scalar starting %#02x %#02x: private part is %d bytes, want %d", first, scalar[1], got, 32+4+wantLen)
		}
		privPEM, err := k.privatePEM(1, "", nil, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		p, err := parseKeyFile(string(privPEM), nil)
		if err != nil {
			t.Fatal(err)
		}
		again := keyFromParsed(t, kt, p)
		if !bytes.Equal(again.classical, scalar) || !bytes.Equal(again.public, k.public) {
			t.Errorf("scalar starting %#02x did not survive the round trip", first)
		}
	}
}

func TestNewCompositeKeyRejectsBadSecrets(t *testing.T) {
	// The order of the P-384 group: not a valid private scalar, like zero.
	order := elliptic.P384().Params().N.Bytes()
	for _, c := range []struct {
		kt        keyType
		seed      []byte
		classical []byte
	}{
		{keyMldsa87P384, randomSeed(t), make([]byte, p384ScalarSize)},
		{keyMldsa87P384, randomSeed(t), order},
		{keyMldsa87P384, randomSeed(t), bytes.Repeat([]byte{0xff}, p384ScalarSize)},
		{keyMldsa87P384, randomSeed(t), randomBytes(t, 32)},
		{keyMldsa87P384, randomBytes(t, 31), fixedClassical(keyMldsa87P384)},
		{keyMldsa44Ed25519, randomSeed(t), randomBytes(t, 48)},
		{keyMldsa44Ed25519, randomBytes(t, 33), fixedClassical(keyMldsa44Ed25519)},
	} {
		if _, err := newCompositeKey(c.kt, c.seed, c.classical); err == nil {
			t.Errorf("%v: a %d byte seed with classical secret % x was accepted", c.kt, len(c.seed), c.classical)
		}
	}
}

func TestFastRhoMatchesRealKeyGeneration(t *testing.T) {
	for _, kt := range keyTypes {
		seeds := [][]byte{make([]byte, 32), bytes.Repeat([]byte{0xff}, 32)}
		for _, name := range []string{referenceName(kt) + "_1", referenceName(kt) + "_2"} {
			p, err := parseKeyFile(readTestdata(t, name), nil)
			if err != nil {
				t.Fatal(err)
			}
			seed, _ := secretsFromParsed(t, kt, p)
			seeds = append(seeds, seed)
		}
		for i := 0; i < 64; i++ {
			seeds = append(seeds, randomSeed(t))
		}
		h := newRhoHasher(kt)
		for _, seed := range seeds {
			k, err := newCompositeKey(kt, seed, fixedClassical(kt))
			if err != nil {
				t.Fatal(err)
			}
			var rho [32]byte
			h.rho(&rho, seed)
			if rho != *k.rho() {
				t.Fatalf("%v: fast rho differs for seed %x", kt, seed)
			}
		}
	}
}

// The two parameter sets hash different bytes after the seed, so one seed
// gives two unrelated public seeds.
func TestRhoDependsOnTheKeyType(t *testing.T) {
	seed := randomSeed(t)
	var a, b [32]byte
	newRhoHasher(keyMldsa87P384).rho(&a, seed)
	newRhoHasher(keyMldsa44Ed25519).rho(&b, seed)
	if a == b {
		t.Error("both key types derive the same rho")
	}
}

func TestMatchRhoAgreesWithPublicKeyLine(t *testing.T) {
	for _, kt := range keyTypes {
		for i := 0; i < 50; i++ {
			k := randomKey(t, kt)
			line := string(k.publicLine())
			text := searchedText(t, kt, line)
			for _, n := range []int{1, 3, 6, searchableLen} {
				for _, off := range []int{0, 10, searchableLen - n} {
					if off+n > searchableLen {
						continue
					}
					target := text[off : off+n]
					if !testMatcher(t, kt, target, false).matchRho(k.rho()) {
						t.Fatalf("%v: %q not found in %s", kt, target, text)
					}
					if !testMatcher(t, kt, strings.ToUpper(target), true).matchRho(k.rho()) {
						t.Fatalf("%v: %q not found case-insensitively in %s", kt, target, text)
					}
				}
			}
			// Neither the fixed header nor the text after the searched part
			// may count as a match.
			if testMatcher(t, kt, kt.fixedHeader()[:20], false).matchRho(k.rho()) {
				t.Fatalf("%v: matched the fixed header", kt)
			}
			after := line[len(kt.sshName())+1+len(kt.fixedHeader())+40:][:12]
			if testMatcher(t, kt, after, false).matchRho(k.rho()) {
				t.Fatalf("%v: matched text beyond the searched part", kt)
			}
		}
	}
}

func TestMatchRhoAgreesWithPlainTextSearch(t *testing.T) {
	for _, target := range []string{"A", "b", "Zz", "a0", "9+", "/A", "+", "/"} {
		for _, fold := range []bool{false, true} {
			m := testMatcher(t, keyMldsa87P384, target, fold)
			for i := 0; i < 300; i++ {
				var rho [32]byte
				copy(rho[:], randomSeed(t))
				text := base64.StdEncoding.EncodeToString(append(rho[:], 0))[:searchableLen]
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

func TestNewMatcherValidation(t *testing.T) {
	for _, kt := range keyTypes {
		for _, bad := range []string{"", "ssh-mldsa", "a b", "abc=", "héllo", strings.Repeat("a", 43)} {
			if _, err := newMatcher(kt, bad, false); err == nil {
				t.Errorf("%v: target %q was accepted", kt, bad)
			}
		}
		for _, good := range []string{"a", "Yeg", "a+/9", strings.Repeat("a", 42)} {
			if _, err := newMatcher(kt, good, false); err != nil {
				t.Errorf("%v: target %q was rejected: %v", kt, good, err)
			}
		}
		_, err := newMatcher(kt, strings.Repeat("a", 43), false)
		want := "target is 43 characters, but only the first 42 characters after the fixed header are searched"
		if err == nil || err.Error() != want {
			t.Errorf("%v: error for a long target: %v", kt, err)
		}
	}
}

func TestExpectedAttempts(t *testing.T) {
	for _, c := range []struct {
		target string
		fold   bool
		want   float64
	}{
		{"a", false, 64.0 / 42},
		{"ab", false, 64 * 64.0 / 41},
		{"ab", true, 32 * 32.0 / 41},
		{"a1", true, 32 * 64.0 / 41},
		{strings.Repeat("A", 42), false, 0}, // 64^42, checked below
	} {
		got := testMatcher(t, keyMldsa87P384, c.target, c.fold).expectedAttempts()
		if c.want == 0 {
			if got < 1e75 {
				t.Errorf("%q: %g attempts", c.target, got)
			}
			continue
		}
		if diff := got/c.want - 1; diff > 1e-12 || diff < -1e-12 {
			t.Errorf("%q (fold %v): %g attempts, want %g", c.target, c.fold, got, c.want)
		}
	}
}

func TestSearchFindsValidKey(t *testing.T) {
	for _, kt := range keyTypes {
		m := testMatcher(t, kt, "abc", true)
		var total atomic.Uint64
		var stop atomic.Bool
		results := make(chan result, 1)
		search(m, &total, &stop, results)
		res := <-results
		if res.err != nil {
			t.Fatal(res.err)
		}
		if res.key.keyType != kt {
			t.Errorf("%v: the search returned a %v key", kt, res.key.keyType)
		}
		text := searchedText(t, kt, string(res.key.publicLine()))
		if !strings.Contains(strings.ToLower(text), "abc") {
			t.Errorf("%v: %s does not contain the target", kt, text)
		}
		if total.Load() == 0 {
			t.Errorf("%v: no attempts were counted", kt)
		}
		// The two halves must not share key material.
		if bytes.Contains(res.key.classical, res.key.mldsaSeed[:]) {
			t.Errorf("%v: both halves use the same secret", kt)
		}
	}
}

func TestSearchStopsWhenAsked(t *testing.T) {
	m := testMatcher(t, keyMldsa87P384, strings.Repeat("z", 40), false)
	var total atomic.Uint64
	var stop atomic.Bool
	stop.Store(true)
	results := make(chan result, 1)
	search(m, &total, &stop, results)
	select {
	case res := <-results:
		t.Errorf("a stopped search reported %+v", res)
	default:
	}
}

func TestFinishCompositeRejectsSeedThatDoesNotMatch(t *testing.T) {
	for _, kt := range keyTypes {
		seed := randomSeed(t)
		var rho [32]byte
		newRhoHasher(kt).rho(&rho, seed)
		text := base64.StdEncoding.EncodeToString(append(rho[:], 0))
		if _, err := finishComposite(testMatcher(t, kt, text[5:9], false), seed); err != nil {
			t.Error(err)
		}
		if _, err := finishComposite(testMatcher(t, kt, strings.Repeat("z", 30), false), seed); err == nil {
			t.Errorf("%v: a seed without the target was accepted", kt)
		}
	}
}

// Two keys finished from the same ML-DSA seed must get different classical
// halves: that half comes fresh from the operating system each time.
func TestFinishCompositeDrawsAFreshClassicalHalf(t *testing.T) {
	for _, kt := range keyTypes {
		seed := randomSeed(t)
		var rho [32]byte
		newRhoHasher(kt).rho(&rho, seed)
		m := testMatcher(t, kt, base64.StdEncoding.EncodeToString(rho[:])[:2], false)
		a, err := finishComposite(m, seed)
		if err != nil {
			t.Fatal(err)
		}
		b, err := finishComposite(m, seed)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Equal(a.classical, b.classical) {
			t.Errorf("%v: the classical half was the same twice", kt)
		}
		if *a.rho() != *b.rho() {
			t.Errorf("%v: the ML-DSA half changed", kt)
		}
	}
}

func TestParseArgsKeyType(t *testing.T) {
	o, err := parseArgs([]string{"hello"})
	if err != nil || o.keyType != keyMldsa87P384 || o.output != "id_mldsa87_p384" {
		t.Errorf("default: %+v, %v", o, err)
	}
	o, err = parseArgs([]string{"-t", "mldsa87-p384", "hello"})
	if err != nil || o.keyType != keyMldsa87P384 || o.output != "id_mldsa87_p384" {
		t.Errorf("-t mldsa87-p384: %+v, %v", o, err)
	}
	o, err = parseArgs([]string{"-t", "mldsa44-ed25519", "hello"})
	if err != nil || o.keyType != keyMldsa44Ed25519 || o.output != "id_mldsa44_ed25519" {
		t.Errorf("-t mldsa44-ed25519: %+v, %v", o, err)
	}
	o, err = parseArgs([]string{"--type", "mldsa44-ed25519", "-o", "mykey", "hello"})
	if err != nil || o.output != "mykey" {
		t.Errorf("--type with -o: %+v, %v", o, err)
	}
	_, err = parseArgs([]string{"-t", "ed25519", "hello"})
	want := "ed25519 keys are no longer generated: 256-bit elliptic curves are being phased out. Use mldsa87-p384 (OpenSSH 10.7 or newer) or mldsa44-ed25519 (OpenSSH 10.6 or newer)"
	if err == nil || err.Error() != want {
		t.Errorf("-t ed25519: %v", err)
	}
	_, err = parseArgs([]string{"-t", "rsa", "hello"})
	want = `unknown key type "rsa" (possible values: mldsa87-p384, mldsa44-ed25519)`
	if err == nil || err.Error() != want {
		t.Errorf("-t rsa: %v", err)
	}
	if _, err := parseArgs([]string{"-o", "", "hello"}); err == nil {
		t.Error("an empty output path was accepted")
	}
}

func TestKeyTypeNames(t *testing.T) {
	for _, c := range []struct {
		kt                          keyType
		name, sshName, output, need string
	}{
		{keyMldsa87P384, "mldsa87-p384", "ssh-mldsa87-p384", "id_mldsa87_p384", "10.7"},
		{keyMldsa44Ed25519, "mldsa44-ed25519", "ssh-mldsa44-ed25519", "id_mldsa44_ed25519", "10.6"},
	} {
		if c.kt.String() != c.name || c.kt.sshName() != c.sshName || c.kt.defaultOutput() != c.output || c.kt.minOpenSSH() != c.need {
			t.Errorf("%v: %s %s %s", c.kt, c.kt.sshName(), c.kt.defaultOutput(), c.kt.minOpenSSH())
		}
		if got, err := parseKeyType(c.name); err != nil || got != c.kt {
			t.Errorf("parseKeyType(%q) = %v, %v", c.name, got, err)
		}
	}
}

// Only the start of the key, up to the end of the searched characters, is
// shown on screen.
func TestPublicKeySummary(t *testing.T) {
	for _, kt := range keyTypes {
		k := randomKey(t, kt)
		line := strings.TrimSpace(string(k.publicLine()))
		got := publicKeySummary(kt, k.publicLine(), "dir/key.pub")
		shown := kt.sshName() + " " + kt.fixedHeader() + searchedText(t, kt, line)
		if !strings.HasPrefix(got, shown+"... (") || !strings.HasPrefix(line, shown) {
			t.Errorf("%v: summary %s", kt, got)
		}
		rest := len(line) - len(shown)
		if want := shown + "... (" + big.NewInt(int64(rest)).String() + " more characters; the whole key is in dir/key.pub)"; got != want {
			t.Errorf("%v: summary %s, want %s", kt, got, want)
		}
	}
}

func BenchmarkSearch(b *testing.B) {
	for _, kt := range keyTypes {
		b.Run(kt.String(), func(b *testing.B) {
			m, _ := newMatcher(kt, "zzzzzzzzzzzz", false)
			h := newRhoHasher(kt)
			seed := make([]byte, 32)
			var rho [32]byte
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				seed[i&31]++
				h.rho(&rho, seed)
				m.matchRho(&rho)
			}
		})
	}
}
