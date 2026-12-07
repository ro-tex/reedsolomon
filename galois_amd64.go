//go:build amd64 && !purego

package reedsolomon

// mulAddAVX2 sets out[off:off+n] = sum over j of c_j * inputs[j][off:off+n],
// where c_j is described by tables[64*j : 64*(j+1)] (see nibbleTables).
// n must be a multiple of 64, len(tables) must be 64*len(inputs), and every
// input and out must be at least off+n bytes long. Implemented in
// galois_amd64.s.
//
//go:noescape
func mulAddAVX2(tables []byte, inputs [][]byte, out []byte, off, n int)

func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax, edx uint32)

// hasAVX2 reports whether the CPU and OS support AVX2.
var hasAVX2 = detectAVX2()

func detectAVX2() bool {
	maxID, _, _, _ := cpuid(0, 0)
	if maxID < 7 {
		return false
	}
	_, _, ecx1, _ := cpuid(1, 0)
	const osxsave, avx = 1 << 27, 1 << 28
	if ecx1&osxsave == 0 || ecx1&avx == 0 {
		return false
	}
	// The OS must save the XMM and YMM registers on context switches.
	if eax, _ := xgetbv(); eax&6 != 6 {
		return false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	return ebx7&(1<<5) != 0
}
