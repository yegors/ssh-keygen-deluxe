# OpenSSH reference keys

These files are copied unchanged from `regress/unittests/sshkey/testdata/` in
[openssh-portable](https://github.com/openssh/openssh-portable) (BSD licence).
They are `ssh-mldsa44-ed25519` keys written by OpenSSH itself, and the tests of
both implementations check that this tool derives the same public keys from the
same seeds and writes the same files, byte for byte.

| File | Contents |
|---|---|
| `mldsa44_ed25519_1`, `mldsa44_ed25519_2` | Private keys, not encrypted |
| `*.pub`, `*.fp` | Their public keys and SHA256 fingerprints |
| `mldsa44_ed25519_1_pw` | Key 1 encrypted with the passphrase in `pw` |

They are test vectors and must never be used as real keys.
