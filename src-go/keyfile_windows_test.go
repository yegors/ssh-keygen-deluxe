//go:build windows

package main

import (
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
)

// The private key must carry a protected access list (no inheritance from the
// folder) with exactly three entries: the current user, SYSTEM, Administrators.
func TestPrivateKeyACL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "key")
	if err := writeKeyFile(path, []byte("secret"), true, false); err != nil {
		t.Fatal(err)
	}
	sd, err := windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		t.Fatal(err)
	}
	sddl := sd.String()
	user, err := windows.GetCurrentProcessToken().GetTokenUser()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(sddl, "D:P") {
		t.Errorf("access list is not protected from inheritance: %s", sddl)
	}
	if n := strings.Count(sddl, "(A;"); n != 3 {
		t.Errorf("access list has %d allow entries, want 3: %s", n, sddl)
	}
	for _, want := range []string{user.User.Sid.String(), ";SY)", ";BA)"} {
		if !strings.Contains(sddl, want) {
			t.Errorf("access list is missing %s: %s", want, sddl)
		}
	}
	if strings.Contains(sddl, "(D;") || strings.Contains(sddl, ";ID;") {
		t.Errorf("unexpected deny or inherited entries: %s", sddl)
	}

	// Replacing an existing file with -f must keep the restricted list.
	if err := writeKeyFile(path, []byte("secret2"), true, true); err != nil {
		t.Fatal(err)
	}
	sd, err = windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		t.Fatal(err)
	}
	if got := sd.String(); got != sddl {
		t.Errorf("access list changed after forced overwrite:\n before %s\n after  %s", sddl, got)
	}
}
