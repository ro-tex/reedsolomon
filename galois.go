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

// useAVX2 selects the AVX2 kernel. It is a variable so tests can compare the
// assembly against the pure-Go code.
var useAVX2 = hasAVX2

// nibbleTables[c] holds the lookup tables for multiplying by c, in the layout
// mulAddAVX2 expects: bytes 0-15 are c*x and bytes 32-47 are c*(x<<4), for
// x in 0..15. Each 16-byte table is repeated (bytes 16-31 and 48-63) because
// the AVX2 shuffle instruction looks up within each 16-byte half separately.
var nibbleTables [256][64]byte

func init() {
	for c := range 256 {
		for x := range 16 {
			lo := mulTable[c][x]
			hi := mulTable[c][x<<4]
			nibbleTables[c][x], nibbleTables[c][16+x] = lo, lo
			nibbleTables[c][32+x], nibbleTables[c][48+x] = hi, hi
		}
	}
}

// buildTables returns, for each row, the concatenated nibble tables of its
// coefficients, ready for mulAddAVX2. It returns nil when AVX2 is not used.
func buildTables(rows matrix) [][]byte {
	if !useAVX2 {
		return nil
	}
	tables := make([][]byte, len(rows))
	for r, row := range rows {
		t := make([]byte, 64*len(row))
		for j, c := range row {
			copy(t[64*j:], nibbleTables[c][:])
		}
		tables[r] = t
	}
	return tables
}
