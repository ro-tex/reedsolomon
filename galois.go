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

//go:generate go run gen_simd.go

// maxOutputsPerPass is the most output shards a SIMD kernel computes in one
// pass over the inputs. More outputs are done in several passes.
const maxOutputsPerPass = 4

// simdKernel computes len(outs) (1 to maxOutputsPerPass) output shards over
// bytes [off, off+n) in one pass; n must be a multiple of 64. tables is laid
// out as described in gen_simd.go.
type simdKernel func(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

// useSIMD selects the assembly kernels. It is a variable so tests can compare
// them against the pure-Go code.
var useSIMD = hasSIMD

// nibbleTables[c] holds the lookup tables for multiplying by c: bytes 0-15 are
// c*x and bytes 32-47 are c*(x<<4), for x in 0..15. Each 16-byte table is
// repeated (bytes 16-31 and 48-63) because the AVX2 shuffle instruction looks
// up within each 16-byte half of a register separately.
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

// buildTables returns the SIMD lookup tables for rows: one table per group
// of up to maxOutputsPerPass consecutive rows, in the input-major layout the
// kernels expect. It returns nil when the SIMD kernels are not used.
func buildTables(rows matrix) [][]byte {
	if !useSIMD || len(rows) == 0 {
		return nil
	}
	var tables [][]byte
	for g := 0; g < len(rows); g += maxOutputsPerPass {
		group := rows[g:min(g+maxOutputsPerPass, len(rows))]
		k := len(group[0])
		t := make([]byte, 64*k*len(group))
		for j := range k {
			for o, row := range group {
				copy(t[64*(j*len(group)+o):], nibbleTables[row[j]][:])
			}
		}
		tables = append(tables, t)
	}
	return tables
}
