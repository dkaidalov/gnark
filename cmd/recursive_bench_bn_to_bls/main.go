package main

import (
	"fmt"
	"math/big"
	"os"
	"runtime"
	"time"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/std/algebra"
	"github.com/consensys/gnark/std/algebra/emulated/sw_bn254"
	"github.com/consensys/gnark/std/math/emulated"
	stdgroth16 "github.com/consensys/gnark/std/recursion/groth16"
)

// =====================================================================
// BN254-in-BLS12-381 Recursive Groth16 Benchmark
//
// Inner proof:  Groth16 on BN254
// Outer circuit: compiled over BLS12-381, verifying BN254 proof
//                using emulated BN254 field arithmetic
// =====================================================================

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

func computeInnerProof(field, outer *big.Int) (constraint.ConstraintSystem, groth16.VerifyingKey, witness.Witness, groth16.Proof) {
	innerCcs, err := frontend.Compile(field, r1cs.NewBuilder, &InnerCircuit{})
	if err != nil {
		panic(err)
	}
	fmt.Printf("  Inner circuit constraints: %d\n", innerCcs.GetNbConstraints())

	innerPK, innerVK, err := groth16.Setup(innerCcs)
	if err != nil {
		panic(err)
	}

	innerAssignment := &InnerCircuit{
		P: 3,
		Q: 5,
		N: 15,
	}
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
	fmt.Println("=== BN254-in-BLS12-381 Recursive Groth16 Benchmark ===")
	fmt.Println("  Inner proof:   Groth16/BN254")
	fmt.Println("  Outer circuit: Groth16/BLS12-381 (emulated BN254 verification)")
	fmt.Printf("  GOMAXPROCS = %d\n\n", runtime.GOMAXPROCS(0))

	// ----------------------------------------------------------------
	// Step 1: Inner proof on BN254
	// ----------------------------------------------------------------
	fmt.Println("[Step 1] Computing inner BN254 Groth16 proof...")
	t := time.Now()
	innerCcs, innerVK, innerWitness, innerProof := computeInnerProof(
		ecc.BN254.ScalarField(),      // inner circuit field
		ecc.BLS12_381.ScalarField(),  // outer circuit field (affects commitment hash)
	)
	fmt.Printf("  Inner proof done in %s\n\n", time.Since(t))

	// ----------------------------------------------------------------
	// Step 2: Convert to in-circuit types (emulated BN254 types)
	// ----------------------------------------------------------------
	fmt.Println("[Step 2] Converting native objects to in-circuit witness values...")
	// We use sw_bn254 types because the inner proof is on BN254 curve
	// The outer circuit will emulate BN254 arithmetic over BLS12-381's scalar field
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

	// ----------------------------------------------------------------
	// Step 3: Compile outer circuit over BLS12-381
	// ----------------------------------------------------------------
	fmt.Println("[Step 3] Compiling outer circuit (BN254 verifier as R1CS over BLS12-381)...")
	printMemStats("before compile")
	t = time.Now()

	outerCircuit := &OuterCircuit[sw_bn254.ScalarField, sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl]{
		InnerWitness: stdgroth16.PlaceholderWitness[sw_bn254.ScalarField](innerCcs),
		VerifyingKey: stdgroth16.PlaceholderVerifyingKey[sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl](innerCcs),
	}

	// KEY DIFFERENCE: compile over BLS12-381 scalar field, not BN254
	ccs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), r1cs.NewBuilder, outerCircuit)
	if err != nil {
		panic("compile failed: " + err.Error())
	}
	compileDuration := time.Since(t)

	fmt.Printf("  Outer circuit constraints:      %d\n", ccs.GetNbConstraints())
	fmt.Printf("  Outer circuit public variables:  %d\n", ccs.GetNbPublicVariables())
	fmt.Printf("  Outer circuit secret variables:  %d\n", ccs.GetNbSecretVariables())
	fmt.Printf("  Compile time: %s\n", compileDuration)
	printMemStats("after compile")
	fmt.Println()

	// ----------------------------------------------------------------
	// Step 4: Groth16 Setup for outer circuit (on BLS12-381)
	// ----------------------------------------------------------------
	fmt.Println("[Step 4] Running Groth16 Setup for outer circuit (UNSAFE - not MPC)...")
	printMemStats("before setup")
	t = time.Now()

	pk, vk, err := groth16.Setup(ccs)
	if err != nil {
		panic("setup failed: " + err.Error())
	}
	setupDuration := time.Since(t)

	fmt.Printf("  Setup time: %s\n", setupDuration)
	printMemStats("after setup")
	fmt.Println()

	// ----------------------------------------------------------------
	// Step 5: Create witness
	// ----------------------------------------------------------------
	fmt.Println("[Step 5] Creating outer witness...")
	t = time.Now()

	outerAssignment := &OuterCircuit[sw_bn254.ScalarField, sw_bn254.G1Affine, sw_bn254.G2Affine, sw_bn254.GTEl]{
		InnerWitness: circuitWitness,
		Proof:        circuitProof,
		VerifyingKey: circuitVk,
	}
	// KEY DIFFERENCE: witness created over BLS12-381 scalar field
	secretWitness, err := frontend.NewWitness(outerAssignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic("secret witness failed: " + err.Error())
	}
	publicWitness, err := secretWitness.Public()
	if err != nil {
		panic("public witness failed: " + err.Error())
	}
	fmt.Printf("  Witness creation time: %s\n\n", time.Since(t))

	// ----------------------------------------------------------------
	// Step 6: Prove (outer proof on BLS12-381)
	// ----------------------------------------------------------------
	fmt.Println("[Step 6] Proving outer circuit (this is the heavy step)...")
	printMemStats("before prove")
	t = time.Now()

	outerProof, err := groth16.Prove(ccs, pk, secretWitness)
	if err != nil {
		panic("proving failed: " + err.Error())
	}
	proveDuration := time.Since(t)

	fmt.Printf("  Prove time: %s\n", proveDuration)
	printMemStats("after prove")
	fmt.Println()

	// ----------------------------------------------------------------
	// Step 7: Verify
	// ----------------------------------------------------------------
	fmt.Println("[Step 7] Verifying outer proof...")
	t = time.Now()

	err = groth16.Verify(outerProof, vk, publicWitness)
	if err != nil {
		panic("verification failed: " + err.Error())
	}
	verifyDuration := time.Since(t)
	fmt.Printf("  Verify time: %s\n\n", verifyDuration)

	// ----------------------------------------------------------------
	// Summary
	// ----------------------------------------------------------------
	fmt.Println("============== SUMMARY ==============")
	fmt.Println("  Scenario:           BN254 -> BLS12-381")
	fmt.Println("  Inner curve:        BN254")
	fmt.Println("  Outer curve:        BLS12-381")
	fmt.Printf("  Outer constraints:  %d\n", ccs.GetNbConstraints())
	fmt.Printf("  Compile time:       %s\n", compileDuration)
	fmt.Printf("  Setup time:         %s\n", setupDuration)
	fmt.Printf("  Prove time:         %s\n", proveDuration)
	fmt.Printf("  Verify time:        %s\n", verifyDuration)
	fmt.Printf("  GOMAXPROCS:         %d\n", runtime.GOMAXPROCS(0))
	printMemStats("final")
	fmt.Println("=====================================")

	// ----------------------------------------------------------------
	// Step 8: TAMPER TEST
	// ----------------------------------------------------------------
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

	_, err = groth16.Prove(ccs, pk, tamperedWitness)
	if err != nil {
		fmt.Printf("  ✅ Prover rejected tampered proof: %s\n", err)
		fmt.Println("  TAMPER TEST PASSED — recursion is real!")
	} else {
		fmt.Println("  ❌ TAMPER TEST FAILED — prover accepted a corrupted inner proof!")
		os.Exit(1)
	}

	_ = innerCcs
	_ = pk
	os.Exit(0)
}
