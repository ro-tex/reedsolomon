//go:build amd64 && !purego

#include "textflag.h"

// func mulAddAVX2(tables []byte, inputs [][]byte, out []byte, off, n int)
//
// For each 64-byte block of out, loops over all inputs, multiplying each
// input block by its coefficient using two 16-entry lookups (one for the low
// nibble of each byte, one for the high nibble) and XOR-accumulating into two
// registers. Each output block is stored once.
//
// Register use:
//   R8  tables base      R9  inputs base     R10 number of inputs
//   DI  out cursor       R11 offset into each input
//   CX  remaining 64-byte blocks
//   BX  table cursor     DX  inputs cursor   R12 inputs remaining
//   Y15 0x0f in every byte
TEXT ·mulAddAVX2(SB), NOSPLIT, $0-88
	MOVQ tables_base+0(FP), R8
	MOVQ inputs_base+24(FP), R9
	MOVQ inputs_len+32(FP), R10
	MOVQ out_base+48(FP), DI
	MOVQ off+72(FP), R11
	MOVQ n+80(FP), CX
	ADDQ R11, DI
	SHRQ $6, CX
	JZ   done
	TESTQ R10, R10
	JZ   done

	MOVQ $15, AX
	MOVQ AX, X15
	VPBROADCASTB X15, Y15

block:
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	MOVQ  R8, BX
	MOVQ  R9, DX
	MOVQ  R10, R12

input:
	MOVQ    (DX), SI
	VMOVDQU (BX), Y6             // low-nibble table, duplicated in both lanes
	VMOVDQU 32(BX), Y7           // high-nibble table
	VMOVDQU (SI)(R11*1), Y2
	VMOVDQU 32(SI)(R11*1), Y3
	VPSRLQ  $4, Y2, Y4
	VPSRLQ  $4, Y3, Y5
	VPAND   Y15, Y2, Y2
	VPAND   Y15, Y3, Y3
	VPAND   Y15, Y4, Y4
	VPAND   Y15, Y5, Y5
	VPSHUFB Y2, Y6, Y2
	VPSHUFB Y3, Y6, Y3
	VPSHUFB Y4, Y7, Y4
	VPSHUFB Y5, Y7, Y5
	VPXOR   Y2, Y0, Y0
	VPXOR   Y3, Y1, Y1
	VPXOR   Y4, Y0, Y0
	VPXOR   Y5, Y1, Y1
	ADDQ    $64, BX
	ADDQ    $24, DX              // next slice header in inputs
	DECQ    R12
	JNZ     input

	VMOVDQU Y0, (DI)
	VMOVDQU Y1, 32(DI)
	ADDQ    $64, DI
	ADDQ    $64, R11
	DECQ    CX
	JNZ     block

	VZEROUPPER

done:
	RET

// func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL eaxArg+0(FP), AX
	MOVL ecxArg+4(FP), CX
	CPUID
	MOVL AX, eax+8(FP)
	MOVL BX, ebx+12(FP)
	MOVL CX, ecx+16(FP)
	MOVL DX, edx+20(FP)
	RET

// func xgetbv() (eax, edx uint32)
TEXT ·xgetbv(SB), NOSPLIT, $0-8
	MOVL $0, CX
	BYTE $0x0f; BYTE $0x01; BYTE $0xd0 // XGETBV
	MOVL AX, eax+0(FP)
	MOVL DX, edx+4(FP)
	RET
