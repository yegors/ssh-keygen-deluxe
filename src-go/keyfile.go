package main

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
)

// checkNotExists fails if any of the paths already exist, so that a long
// search is not started only to be refused at the very end.
func checkNotExists(paths ...string) error {
	for _, p := range paths {
		_, err := os.Lstat(p)
		if err == nil {
			return fmt.Errorf("%s already exists (use -f to overwrite)", p)
		}
		if !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	return nil
}

// writeKeyFile writes data to path.
//
// Private files are created readable by the current user only, and the
// restriction is applied atomically at creation rather than afterwards.
// Without force the call fails if path exists. With force the data is written
// to a new file beside it and renamed over the old one, so the old file's
// permissions are never inherited.
func writeKeyFile(path string, data []byte, private, force bool) error {
	if !force {
		return writeExclusive(path, data, private)
	}
	suffix := make([]byte, 8)
	if _, err := rand.Read(suffix); err != nil {
		return err
	}
	tmp := path + ".tmp-" + hex.EncodeToString(suffix)
	if err := writeExclusive(tmp, data, private); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Remove(tmp)
		return err
	}
	return nil
}

func writeExclusive(path string, data []byte, private bool) error {
	f, err := createExclusive(path, private)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	if err == nil {
		err = f.Sync()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(path)
	}
	return err
}

// saveKeyPair writes the private key and then the public key.
func saveKeyPair(privPath, pubPath string, privPEM, pubLine []byte, force bool) error {
	if err := writeKeyFile(privPath, privPEM, true, force); err != nil {
		return fmt.Errorf("writing private key: %w", err)
	}
	if err := writeKeyFile(pubPath, pubLine, false, force); err != nil {
		return fmt.Errorf("writing public key (private key was written to %s): %w", privPath, err)
	}
	return nil
}
