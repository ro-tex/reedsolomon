package reedsolomon

// Arithmetic in the Galois field GF(2^8).
//
// Elements are bytes. Addition and subtraction are both XOR. Multiplication
// is polynomial multiplication modulo the irreducible polynomial
// x^8 + x^4 + x^3 + x^2 + 1 (0x11d), for which 2 is a generator, so every
// non-zero element can be written as 2^i for some 0 <= i < 255.

const fieldPoly = 0x11d

var (
	// expTable[i] = 2^i. Doubled in length so that expTable[logA+logB]
	// never needs a modulo reduction.
	expTable [510]byte
	// logTable[a] = i such that 2^i = a. logTable[0] is unused.
	logTable [256]byte
	// mulTable[a][b] = a*b. 64 KiB; lets the hot loops do a single lookup
	// per byte.
	mulTable [256][256]byte
)

func init() {
	x := 1
	for i := range 255 {
		expTable[i] = byte(x)
		expTable[i+255] = byte(x)
		logTable[x] = byte(i)
		x <<= 1
		if x&0x100 != 0 {
			x ^= fieldPoly
		}
	}
	for a := range 256 {
		for b := range 256 {
			mulTable[a][b] = galMul(byte(a), byte(b))
		}
	}
}

// galMul returns a*b in GF(2^8).
func galMul(a, b byte) byte {
	if a == 0 || b == 0 {
		return 0
	}
	return expTable[int(logTable[a])+int(logTable[b])]
}

// galInv returns the multiplicative inverse of a. It panics if a is zero.
func galInv(a byte) byte {
	if a == 0 {
		panic("reedsolomon: inverse of zero in GF(2^8)")
	}
	return expTable[255-int(logTable[a])]
}

// mulSlice sets out[i] = c * in[i].
func mulSlice(c byte, in, out []byte) {
	out = out[:len(in)]
	switch c {
	case 0:
		clear(out)
	case 1:
		copy(out, in)
	default:
		t := &mulTable[c]
		for i, v := range in {
			out[i] = t[v]
		}
	}
}

// mulSliceXor sets out[i] ^= c * in[i].
func mulSliceXor(c byte, in, out []byte) {
	out = out[:len(in)]
	switch c {
	case 0:
		return
	case 1:
		for i, v := range in {
			out[i] ^= v
		}
	default:
		t := &mulTable[c]
		for i, v := range in {
			out[i] ^= t[v]
		}
	}
}
