//go:build !windows

package main

import "os"

// createExclusive creates a new file, failing if the path already exists
// (O_EXCL also refuses to follow a symlink). Private files get mode 0600 at
// creation, so there is no window in which they are readable by others.
func createExclusive(path string, private bool) (*os.File, error) {
	mode := os.FileMode(0o644)
	if private {
		mode = 0o600
	}
	return os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
}
