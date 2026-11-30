# SSH Key Generator

A high-performance SSH Ed25519 key generator that searches for keys containing a specific sequence in their public key. Available in both **Rust** and **Go** implementations with the same command-line interface.

## What It Does

The tool generates Ed25519 key pairs until it finds one whose public key text contains your target sequence, then writes the pair in OpenSSH format. Both implementations use every CPU thread.

## Performance

Measured on a Ryzen 9 9950X3D (16 cores, 32 threads), Windows 11:

| Implementation | Keys per second |
|---|---|
| 🐹 Go | ~1,900,000 |
| 🦀 Rust (`NATIVE=1` build) | ~2,000,000 |
| 🦀 Rust (portable build) | ~1,800,000 |

Almost all of the time goes into one elliptic-curve multiplication per candidate, which OpenSSH's key format makes unavoidable (the private key is stored as a seed, so candidates cannot be stepped incrementally). The Go version shares one field inversion across each batch of 256 candidates; the Rust version derives each key with stock `ed25519-dalek`.

## Requirements

### Rust Implementation
```bash
# Install Rust toolchain
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```

### Go Implementation
```bash
# Install Go 1.24 or later
# Visit: https://golang.org/dl/
```

## Building

### Quick Build
```bash
./build-rust.sh
./build-go.sh

# Rust, tuned for this machine's CPU (about 10% faster, not portable)
NATIVE=1 ./build-rust.sh
```

### Cross-Platform Building
```bash
# Example: Build for Linux ARM64
./build-rust.sh linux/arm64
./build-go.sh linux/arm64

# Supported architectures:
# linux/amd64, linux/arm64, darwin/amd64, darwin/arm64, windows/amd64
```

### Tests
```bash
cd src-go && go test ./...
cd src-rust && cargo test --release
```

## Usage

```bash
# Basic usage (case-sensitive)
./dist/ssh-keygen-rust hello
./dist/ssh-keygen-go hello

# Case-insensitive search
./dist/ssh-keygen-rust --ci hello

# Encrypt the private key with a passphrase, write to a chosen path
./dist/ssh-keygen-go -p -o ~/.ssh/id_vanity hello
```

| Option | Meaning |
|---|---|
| `--ci` | Case-insensitive search |
| `-o`, `--output PATH` | Private key file (default `id_ed25519`); the public key goes to `PATH.pub` |
| `-f`, `--force` | Overwrite existing key files |
| `-p`, `--passphrase` | Prompt for a passphrase (no echo) and encrypt the private key |
| `-j`, `--threads N` | Number of worker threads (default: all CPU threads) |

The target may only contain base64 characters (`A-Z a-z 0-9 + /`) and is matched against the 43 characters of the public key that actually depend on the key. The fixed `AAAAC3NzaC1lZDI1NTE5AAAAI` header never counts as a match.

## Output

```
Searching for ed25519 key containing: Yeg (case-sensitive)
Using 32 worker threads; expect about 6394 attempts on average

Match found after 16604 attempts!
Keys written to id_ed25519 and id_ed25519.pub
Public key: ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBj+K9CijOy1PGjumO5hrdYegjSmbD6F1xKDIt6h4M5d
Fingerprint: SHA256:CGZoeiiig1PqfHI3fXIcCMT5N7rdc/Wx1lN1qVv3YCQ
Note: the private key is not passphrase-protected. Add one with: ssh-keygen -p -f id_ed25519
```

Longer searches show a live `Attempts | Rate | Avg | Elapsed` line. When output is not a terminal (a log file or CI job), progress is printed as one line every 10 seconds instead of a redrawn line.

## Security

- **Randomness:** every candidate key gets its own 256-bit seed from the operating system's CSPRNG. Selecting keys by their public text does not weaken them.
- **No silent overwrite:** the tool refuses to start if the output files exist, unless `-f` is given.
- **File permissions:** the private key is created readable by the current user only, atomically at creation. On Linux and macOS that is mode 600; on Windows it is an access list limited to the current user, SYSTEM and Administrators, with inheritance from the folder turned off.
- **Passphrase:** with `-p` the private key is encrypted the way `ssh-keygen` does it (bcrypt KDF, AES-256-CTR). Without it the key is stored unencrypted and the tool says so. When stdin is not a terminal, the passphrase is read as one line from stdin.
- **A vanity pattern is not authentication.** Anyone can generate another key with the same pattern at the same cost, so always verify the full fingerprint.

## Notes

- Each extra character makes the search about 64 times longer (about 32 times for a letter with `--ci`). The tool prints the expected number of attempts before it starts.
- Generated keys are standard OpenSSH Ed25519 keys.
- If the destination becomes unwritable during a long search, the key is saved beside it as `<output>.recovered-<timestamp>` instead of being lost.
