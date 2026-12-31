# OpenSSH reference keys

These files are copied unchanged from `regress/unittests/sshkey/testdata/` in
[openssh-portable](https://github.com/openssh/openssh-portable) (BSD licence).
They are `ssh-mldsa87-p384` and `ssh-mldsa44-ed25519` keys written by OpenSSH
itself, and the tests of both implementations check that this tool derives the
same public keys from the same secrets and writes the same files, byte for
byte. The `mldsa87_p384` files are from release 10.7p1 (tag `V_10_7_P1`).

| File | Contents |
|---|---|
| `mldsa87_p384_1`, `mldsa87_p384_2` | `ssh-mldsa87-p384` private keys, not encrypted |
| `mldsa44_ed25519_1`, `mldsa44_ed25519_2` | `ssh-mldsa44-ed25519` private keys, not encrypted |
| `*.pub`, `*.fp` | Their public keys and SHA256 fingerprints |
| `mldsa87_p384_1_pw`, `mldsa44_ed25519_1_pw` | Key 1 of each type encrypted with the passphrase in `pw` |

They are test vectors and must never be used as real keys.
