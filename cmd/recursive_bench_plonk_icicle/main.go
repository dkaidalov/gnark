//go:build icicle

// PLONK ICICLE GPU Benchmark: Groth16/BN254 -> PLONK/BLS12-381 (GPU-accelerated)
//
// Benchmarks recursive proof verification where an inner Groth16/BN254 proof
// is verified inside an outer PLONK/BLS12-381 circuit, with the PLONK prover
// GPU-accelerated via ICICLE CUDA backend.
//
// Steps:
//  1. Generate an inner Groth16/BN254 proof for a trivial circuit (P*Q=N)
//  2. Compile an outer circuit that verifies the BN254 proof (emulated pairing over BLS12-381)
//  3. Generate KZG SRS and run PLONK Setup (CPU)
//  4. ICICLE GPU Prove for the outer PLONK circuit
//  5. Verify the outer proof (CPU)
//  6. Tamper test to confirm recursive verification is real
//
// Prerequisites:
//  - ICICLE CUDA libraries installed (see cmd/recursive_bench_icicle/README.md)
//  - Set ICICLE_BACKEND_INSTALL_DIR=/usr/local/lib
//
// Usage:
//
//	go run -tags=icicle ./cmd/recursive_bench_plonk_icicle/
package main

import (
	"fmt"
	"math/big"
	"os"
	"runtime"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/std/algebra"
	"github.com/consensys/gnark/std/algebra/emulated/sw_bn254"
	"github.com/consensys/gnark/std/math/emulated"
	stdgroth16 "github.com/consensys/gnark/std/recursion/groth16"
	"github.com/consensys/gnark/test/unsafekzg"

	// ICICLE GPU-accelerated PLONK
	icicle_plonk "github.com/consensys/gnark/backend/accelerated/icicle/plonk"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
)

// InnerCircuit proves knowledge of factorisation P*Q == N
type InnerCircuit struct {
	P, Q frontend.Variable
	N    frontend.Variable `gnark:",public"`
}

func (c *InnerCircuit) Define(api frontend.API) error {
	res := api.Mul(c.P, c.Q)
	api.AssertIsEqual(res, c.N)
	api.AssertIsDifferent(c.P, 1)
	api.AssertIsDifferent(c.Q, 1)
	return nil
}

// OuterCircuit verifies a Groth16 proof in-circuit
type OuterCircuit[FR emulated.FieldParams, G1El algebra.G1ElementT, G2El algebra.G2ElementT, GtEl algebra.GtElementT] struct {
	Proof        stdgroth16.Proof[G1El, G2El]
	VerifyingKey stdgroth16.VerifyingKey[G1El, G2El, GtEl]
	InnerWitness stdgroth16.Witness[FR]
}

func (c *OuterCircuit[FR, G1El, G2El, GtEl]) Define(api frontend.API) error {
	verifier, err := stdgroth16.NewVerifier[FR, G1El, G2El, GtEl](api)
	if err != nil {
		return fmt.Errorf("new verifier: %w", err)
	}
	return verifier.AssertProof(c.VerifyingKey, c.Proof, c.InnerWitness)
}

func computeInnerGroth16Proof(field, outer *big.Int) (constraint.ConstraintSystem, groth16.VerifyingKey, witness.Witness, groth16.Proof) {
	innerCcs, err := frontend.Compile(field, r1cs.NewBuilder, &InnerCircuit{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("  Inner circuit constraints (R1CS): %d\n", innerCcs.GetNbConstraints())

	innerPK, innerVK, err := groth16.Setup(innerCcs)
	if err != nil {
		panic(err)
	}

	innerAssignment := &InnerCircuit{P: 3, Q: 5, N: 15}
	innerWitness, err := frontend.NewWitness(innerAssignment, field)
	if err != nil {
		panic(err)
	}
	innerProof, err := groth16.Prove(innerCcs, innerPK, innerWitness, stdgroth16.GetNativeProverOptions(outer, field))
	if err != nil {
		panic(err)
	}
	innerPubWitness, err := innerWitness.Public()
	if err != nil {
		panic(err)
	}
	err = groth16.Verify(innerProof, innerVK, innerPubWitness, stdgroth16.GetNativeVerifierOptions(outer, field))
	if err != nil {
		panic(err)
	}
	return innerCcs, innerVK, innerPubWitness, innerProof
}

func printMemStats(label string) {
	var m runtime.MemStats
	runtime.ReadMemStats(&m)
	fmt.Printf("  [%s] Alloc = %d MiB, Sys = %d MiB\n", label, m.Alloc/1024/1024, m.Sys/1024/1024)
}

func main() {
	fmt.Println("=== PLONK/BLS12-381 (ICICLE GPU) verifying Groth16/BN254 — Recursive Benchmark ===")
	fmt.Println("  Inner proof:    Groth16/BN254")
	fmt.Println("  Outer backend:  PLONK/BLS12-381 (KZG commitments)")
	fmt.Println("  Acceleration:   ICICLE (CUDA GPU)")
	fmt.Printf("  GOMAXPROCS = %d\n\n", runtime.GOMAXPROCS(0))

	// Step 1: Inner Groth16/BN254 proof
	fmt.Println("[Step 1] Computing inner Groth16/BN254 proof (CPU)...")
	t := time.Now()
	innerCcs, innerVK, innerWitness, innerProof := computeInnerGroth16Proof(
		ecc.BN254.ScalarField(),
		ecc.BLS12_381.ScalarField(),
	)
	fmt.Printf("  Inner proof done in %s\n\n", time.Since(t))

	// Step 2: Convert to in-circuit types
	fmt.Println("[Step 2] Converting native objects to in-circuit witness values...")
	circuitVk, err := stdgroth16.ValueOfVerifyingKey[sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl](innerVK)
	if err != nil {
		panic(err)
	}
	circuitWitness, err := stdgroth16.ValueOfWitness[sw_bn254.ScalarField](innerWitness)
	if err != nil {
		panic(err)
	}
	circuitProof, err := stdgroth16.ValueOfProof[sw_bn254.G1Affine, sw_bn254.G2Affine](innerProof)
	if err != nil {
		panic(err)
	}
	fmt.Println("  Done.\n")

	// Step 3: Compile outer circuit as SparseR1CS (PLONK) over BLS12-381
	fmt.Println("[Step 3] Compiling outer circuit (Groth16/BN254 verifier as SparseR1CS/PLONK over BLS12-381)...")
	printMemStats("before compile")
	t = time.Now()

	outerCircuit := &OuterCircuit[sw_bn254.ScalarField, sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl]{
		InnerWitness: stdgroth16.PlaceholderWitness[sw_bn254.ScalarField](innerCcs),
		VerifyingKey: stdgroth16.PlaceholderVerifyingKey[sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl](innerCcs),
	}

	ccs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, outerCircuit)
	if err != nil {
		panic("compile failed: " + err.Error())
	}
	compileDuration := time.Since(t)

	fmt.Printf("  Outer circuit constraints (SparseR1CS): %d\n", ccs.GetNbConstraints())
	fmt.Printf("  Outer circuit public variables:         %d\n", ccs.GetNbPublicVariables())
	fmt.Printf("  Outer circuit secret variables:         %d\n", ccs.GetNbSecretVariables())
	fmt.Printf("  Compile time: %s\n", compileDuration)
	printMemStats("after compile")
	fmt.Println()

	// Step 4: Generate KZG SRS and run PLONK Setup (wrapped for ICICLE)
	fmt.Println("[Step 4] Generating KZG SRS and running ICICLE PLONK Setup...")
	printMemStats("before SRS+setup")
	t = time.Now()

	srs, srsLagrange, err := unsafekzg.NewSRS(ccs)
	if err != nil {
		panic("SRS generation failed: " + err.Error())
	}
	srsDuration := time.Since(t)
	fmt.Printf("  SRS generation time: %s\n", srsDuration)

	t = time.Now()
	pk, vk, err := icicle_plonk.Setup(ccs, srs, srsLagrange)
	if err != nil {
		panic("PLONK setup failed: " + err.Error())
	}
	setupDuration := time.Since(t)

	fmt.Printf("  PLONK setup time: %s\n", setupDuration)
	fmt.Printf("  Total SRS+setup time: %s\n", srsDuration+setupDuration)
	printMemStats("after SRS+setup")
	fmt.Println()

	// Step 5: Create witness
	fmt.Println("[Step 5] Creating outer witness...")
	t = time.Now()

	outerAssignment := &OuterCircuit[sw_bn254.ScalarField, sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl]{
		InnerWitness: circuitWitness,
		Proof:        circuitProof,
		VerifyingKey: circuitVk,
	}
	secretWitness, err := frontend.NewWitness(outerAssignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic("secret witness failed: " + err.Error())
	}
	publicWitness, err := secretWitness.Public()
	if err != nil {
		panic("public witness failed: " + err.Error())
	}
	fmt.Printf("  Witness creation time: %s\n\n", time.Since(t))

	// Step 6: ICICLE GPU PLONK Prove
	fmt.Println("[Step 6] ICICLE GPU PLONK proving outer circuit (this is the heavy step)...")
	printMemStats("before prove")
	t = time.Now()

	outerProof, err := icicle_plonk.Prove(ccs, pk, secretWitness)
	if err != nil {
		panic("ICICLE PLONK proving failed: " + err.Error())
	}
	proveDuration := time.Since(t)

	fmt.Printf("  PLONK prove time: %s\n", proveDuration)
	printMemStats("after prove")
	fmt.Println()

	// Step 7: Verify (CPU)
	fmt.Println("[Step 7] Verifying outer PLONK proof...")
	t = time.Now()

	err = plonk.Verify(outerProof, vk, publicWitness)
	if err != nil {
		panic("PLONK verification failed: " + err.Error())
	}
	verifyDuration := time.Since(t)
	fmt.Printf("  PLONK verify time: %s\n\n", verifyDuration)

	// Summary
	fmt.Println("============== SUMMARY ==============")
	fmt.Println("  Scenario:           Groth16/BN254 -> PLONK/BLS12-381 (ICICLE GPU)")
	fmt.Println("  Acceleration:       ICICLE (CUDA GPU)")
	fmt.Println("  Inner backend:      Groth16")
	fmt.Println("  Inner curve:        BN254")
	fmt.Println("  Outer backend:      PLONK (KZG)")
	fmt.Println("  Outer curve:        BLS12-381")
	fmt.Printf("  Outer constraints:  %d (SparseR1CS)\n", ccs.GetNbConstraints())
	fmt.Printf("  Compile time:       %s\n", compileDuration)
	fmt.Printf("  SRS gen time:       %s\n", srsDuration)
	fmt.Printf("  PLONK setup time:   %s\n", setupDuration)
	fmt.Printf("  PLONK prove time:   %s\n", proveDuration)
	fmt.Printf("  PLONK verify time:  %s\n", verifyDuration)
	fmt.Printf("  GOMAXPROCS:         %d\n", runtime.GOMAXPROCS(0))
	printMemStats("final")
	fmt.Println("=====================================")

	// Step 8: TAMPER TEST
	fmt.Println("\n[Step 8] TAMPER TEST: corrupting inner public witness, attempting to prove again...")
	fmt.Println("  (If the recursive verifier is real, the prover MUST fail)")
	fmt.Println("  Original inner public input N=15, tampering to N=99...")

	tamperedInnerWitness := circuitWitness
	tamperedInnerWitness.Public[0] = emulated.ValueOf[sw_bn254.ScalarField](99)

	tamperedAssignment := &OuterCircuit[sw_bn254.ScalarField, sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl]{
		InnerWitness: tamperedInnerWitness,
		Proof:        circuitProof,
		VerifyingKey: circuitVk,
	}
	tamperedWitness, err := frontend.NewWitness(tamperedAssignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		fmt.Printf("  ✅ Witness creation failed (expected): %s\n", err)
		fmt.Println("  TAMPER TEST PASSED — recursion is real!")
		os.Exit(0)
	}

	_, err = icicle_plonk.Prove(ccs, pk, tamperedWitness)
	if err != nil {
		fmt.Printf("  ✅ ICICLE PLONK prover rejected tampered proof: %s\n", err)
		fmt.Println("  TAMPER TEST PASSED — recursion is real!")
	} else {
		fmt.Println("  ❌ TAMPER TEST FAILED — prover accepted a corrupted inner proof!")
		os.Exit(1)
	}

	_ = innerCcs
	_ = pk
	_ = plonk_bls12381.Proof{}
	os.Exit(0)
}
