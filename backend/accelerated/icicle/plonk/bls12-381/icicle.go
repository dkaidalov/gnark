// Copyright 2025-2026 Consensys Software Inc.
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

//go:build icicle

package bls12381

import (
	"context"
	"errors"
	"fmt"
	"hash"
	"math/big"
	"math/bits"
	"os"
	"runtime"
	"sync"
	"time"
	"golang.org/x/sync/errgroup"

	"github.com/consensys/gnark-crypto/ecc"

	curve "github.com/consensys/gnark-crypto/ecc/bls12-381"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fp"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr/fft"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr/hash_to_field"
	"github.com/consensys/gnark-crypto/ecc/bls12-381/fr/iop"

	"github.com/consensys/gnark-crypto/ecc/bls12-381/kzg"
	fiatshamir "github.com/consensys/gnark-crypto/fiat-shamir"
	"github.com/consensys/gnark/backend"
	"github.com/consensys/gnark/backend/accelerated/icicle"
	plonk_bls12381 "github.com/consensys/gnark/backend/plonk/bls12-381"
	"github.com/consensys/gnark/backend/witness"

	"github.com/consensys/gnark/constraint"
	cs "github.com/consensys/gnark/constraint/bls12-381"
	"github.com/consensys/gnark/constraint/solver"
	fcs "github.com/consensys/gnark/frontend/cs"
	"github.com/consensys/gnark/internal/utils"
	"github.com/consensys/gnark/logger"

	icicle_core "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/core"
	icicle_bls12381 "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/curves/bls12381"
	icicle_msm "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/curves/bls12381/msm"
	icicle_ntt "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/curves/bls12381/ntt"
	icicle_runtime "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/runtime"
)

// -------------------------------------------------------------------------
// Constants
// -------------------------------------------------------------------------

const (
	id_L int = iota
	id_R
	id_O
	id_Z
	id_ZS
	id_Ql
	id_Qr
	id_Qm
	id_Qo
	id_Qk
	id_S1
	id_S2
	id_S3
	id_Qci // [ .. , Qc_i, Pi_i, ...]
)

// blinding factors
const (
	id_Bl int = iota
	id_Br
	id_Bo
	id_Bz
	nb_blinding_polynomials
)

// blinding orders (-1 to deactivate)
const (
	order_blinding_L = 1
	order_blinding_R = 1
	order_blinding_O = 1
	order_blinding_Z = 2
)

// -------------------------------------------------------------------------
// GPU synchronization globals
// -------------------------------------------------------------------------

var isProfileMode bool
var isDebugMode bool

var (
	nttDomainMu          sync.Mutex
	nttDomainMaxByDevice = make(map[int32]uint64)
	deviceProveMu        = make(map[int32]*sync.Mutex)
	deviceProveMuLock    sync.Mutex
)

func init() {
	_, isProfileMode = os.LookupEnv("ICICLE_STEP_PROFILE")
	_, isDebugMode = os.LookupEnv("ICICLE_DEBUG")
}

// getDeviceProveMutex returns the per-device exclusive mutex for GPU operations.
func getDeviceProveMutex(deviceID int32) *sync.Mutex {
	deviceProveMuLock.Lock()
	defer deviceProveMuLock.Unlock()
	if _, exists := deviceProveMu[deviceID]; !exists {
		deviceProveMu[deviceID] = &sync.Mutex{}
	}
	return deviceProveMu[deviceID]
}

// -------------------------------------------------------------------------
// instance struct
// -------------------------------------------------------------------------

// represents a Prover instance
type instance struct {
	ctx context.Context

	pk    *ProvingKey
	proof *plonk_bls12381.Proof
	spr   *cs.SparseR1CS
	opt   *backend.ProverConfig

	fs             *fiatshamir.Transcript
	kzgFoldingHash hash.Hash // for KZG folding
	htfFunc        hash.Hash // hash to field function

	// polynomials
	x                         []*iop.Polynomial // x stores tracks the polynomial we need
	bp                        []*iop.Polynomial // blinding polynomials
	h                         *iop.Polynomial   // h is the quotient polynomial
	blindedZ                  []fr.Element       // blindedZ is the blinded version of Z
	quotientShardsRandomizers [2]fr.Element      // random elements for blinding the shards of the quotient

	precomputedDenominators    []fr.Element // stores the denominators of the Lagrange polynomials
	linearizedPolynomial       []fr.Element
	linearizedPolynomialDigest kzg.Digest

	fullWitness witness.Witness

	// bsb22 commitment stuff
	commitmentInfo constraint.PlonkCommitments
	commitmentVal  []fr.Element
	cCommitments   []*iop.Polynomial

	// challenges
	gamma, beta, alpha, zeta fr.Element

	// channel to wait for the steps
	chLRO,
	chQk,
	chbp,
	chZ,
	chH,
	chRestoreLRO,
	chZOpening,
	chLinearizedPolynomial,
	chGammaBeta chan struct{}

	domain0, domain1 *fft.Domain

	trace *plonk_bls12381.Trace

	// GPU context
	device *icicle_runtime.Device
}

// -------------------------------------------------------------------------
// Prove - main entry point (GPU-accelerated)
// -------------------------------------------------------------------------

func Prove(spr *cs.SparseR1CS, pk *ProvingKey, fullWitness witness.Witness, cfg *icicle.Config) (*plonk_bls12381.Proof, error) {

	log := logger.Logger().With().
		Str("curve", spr.CurveID().String()).
		Int("nbConstraints", spr.GetNbConstraints()).
		Str("backend", "plonk").
		Str("acceleration", "icicle").Logger()

	// parse the options
	opt, err := backend.NewProverConfig(cfg.ProverOpts...)
	if err != nil {
		return nil, fmt.Errorf("get prover options: %w", err)
	}

	pk.PinToGPU = cfg.PinToGPU

	// GPU device setup
	device := icicle_runtime.CreateDevice(cfg.Backend.String(), cfg.DeviceID)

	if err := pk.setupDevicePointers(&device); err != nil {
		return nil, fmt.Errorf("setup device pointers: %w", err)
	}

	// Acquire exclusive lock to serialize ALL GPU operations on this device
	proveMu := getDeviceProveMutex(device.Id)
	proveMu.Lock()
	defer proveMu.Unlock()

	start := time.Now()

	// init instance
	g, ctx := errgroup.WithContext(context.Background())
	s, err := newInstance(ctx, spr, pk, fullWitness, &opt, &device)
	if err != nil {
		return nil, fmt.Errorf("new instance: %w", err)
	}

	// solve constraints
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] solveConstraints START")
		t := time.Now()
		err := s.solveConstraints()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] solveConstraints DONE")
		return err
	})

	// complete qk
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] completeQk START")
		t := time.Now()
		err := s.completeQk()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] completeQk DONE")
		return err
	})

	// init blinding polynomials
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] initBlindingPolynomials START")
		t := time.Now()
		err := s.initBlindingPolynomials()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] initBlindingPolynomials DONE")
		return err
	})

	// derive gamma, beta (copy constraint)
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] deriveGammaAndBeta START")
		t := time.Now()
		err := s.deriveGammaAndBeta()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] deriveGammaAndBeta DONE")
		return err
	})

	// compute accumulating ratio for the copy constraint
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] buildRatioCopyConstraint START")
		t := time.Now()
		err := s.buildRatioCopyConstraint()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] buildRatioCopyConstraint DONE")
		return err
	})

	// compute h
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] computeQuotient START")
		t := time.Now()
		err := s.computeQuotient()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] computeQuotient DONE")
		return err
	})

	// open Z (blinded) at wz (proof.ZShiftedOpening)
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] openZ START")
		t := time.Now()
		err := s.openZ()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] openZ DONE")
		return err
	})

	// linearized polynomial
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] computeLinearizedPolynomial START")
		t := time.Now()
		err := s.computeLinearizedPolynomial()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] computeLinearizedPolynomial DONE")
		return err
	})

	// Batch opening
	g.Go(func() error {
		log.Debug().Msg("[ICICLE-DBG] batchOpening START")
		t := time.Now()
		err := s.batchOpening()
		log.Debug().Dur("took", time.Since(t)).Msg("[ICICLE-DBG] batchOpening DONE")
		return err
	})

	if err := g.Wait(); err != nil {
		return nil, err
	}

	log.Debug().Dur("took", time.Since(start)).Msg("prover done")
	return s.proof, nil
}

// -------------------------------------------------------------------------
// newInstance
// -------------------------------------------------------------------------

func newInstance(ctx context.Context, spr *cs.SparseR1CS, pk *ProvingKey, fullWitness witness.Witness, opts *backend.ProverConfig, device *icicle_runtime.Device) (*instance, error) {
	if opts.HashToFieldFn == nil {
		opts.HashToFieldFn = hash_to_field.New([]byte("BSB22-Plonk"))
	}
	s := instance{
		ctx:                    ctx,
		pk:                     pk,
		proof:                  &plonk_bls12381.Proof{},
		spr:                    spr,
		opt:                    opts,
		fullWitness:            fullWitness,
		bp:                     make([]*iop.Polynomial, nb_blinding_polynomials),
		fs:                     fiatshamir.NewTranscript(opts.ChallengeHash, "gamma", "beta", "alpha", "zeta"),
		kzgFoldingHash:         opts.KZGFoldingHash,
		htfFunc:                opts.HashToFieldFn,
		chLRO:                  make(chan struct{}, 1),
		chQk:                   make(chan struct{}, 1),
		chbp:                   make(chan struct{}, 1),
		chGammaBeta:            make(chan struct{}, 1),
		chZ:                    make(chan struct{}, 1),
		chH:                    make(chan struct{}, 1),
		chZOpening:             make(chan struct{}, 1),
		chLinearizedPolynomial: make(chan struct{}, 1),
		chRestoreLRO:           make(chan struct{}, 1),
		device:                 device,
	}
	s.initBSB22Commitments()
	s.x = make([]*iop.Polynomial, id_Qci+2*len(s.commitmentInfo))

	// init fft domains
	nbConstraints := spr.GetNbConstraints()
	sizeSystem := uint64(nbConstraints + len(spr.Public)) // len(spr.Public) is for the placeholder constraints
	s.domain0 = fft.NewDomain(sizeSystem)

	// sampling random numbers for blinding the quotient
	if opts.StatisticalZK {
		s.quotientShardsRandomizers[0].SetRandom()
		s.quotientShardsRandomizers[1].SetRandom()
	}

	// h, the quotient polynomial is of degree 3(n+1)+2, so it's in a 3(n+2) dim vector space,
	// the domain is the next power of 2 superior to 3(n+2). 4*domainNum is enough in all cases
	// except when n<6.
	if sizeSystem < 6 {
		s.domain1 = fft.NewDomain(8*sizeSystem, fft.WithoutPrecompute())
	} else {
		s.domain1 = fft.NewDomain(4*sizeSystem, fft.WithoutPrecompute())
	}

	// build trace
	s.trace = plonk_bls12381.NewTrace(spr, s.domain0)

	return &s, nil
}

// -------------------------------------------------------------------------
// BSB22 commitment handling
// -------------------------------------------------------------------------

func (s *instance) initBSB22Commitments() {
	s.commitmentInfo = s.spr.CommitmentInfo.(constraint.PlonkCommitments)
	s.commitmentVal = make([]fr.Element, len(s.commitmentInfo))
	s.cCommitments = make([]*iop.Polynomial, len(s.commitmentInfo))
	s.proof.Bsb22Commitments = make([]kzg.Digest, len(s.commitmentInfo))

	// override the hint for the commitment constraints
	bsb22ID := solver.GetHintID(fcs.Bsb22CommitmentComputePlaceholder)
	s.opt.SolverOpts = append(s.opt.SolverOpts, solver.OverrideHint(bsb22ID, s.bsb22Hint))
}

// Computing and verifying Bsb22 multi-commits explained in https://hackmd.io/x8KsadW3RRyX7YTCFJIkHg
func (s *instance) bsb22Hint(_ *big.Int, ins, outs []*big.Int) error {
	var err error
	commDepth := int(ins[0].Int64())
	ins = ins[1:]

	res := &s.commitmentVal[commDepth]

	commitmentInfo := s.spr.CommitmentInfo.(constraint.PlonkCommitments)[commDepth]
	committedValues := make([]fr.Element, s.domain0.Cardinality)
	offset := s.spr.GetNbPublicVariables()
	for i := range ins {
		committedValues[offset+commitmentInfo.Committed[i]].SetBigInt(ins[i])
	}
	if _, err = committedValues[offset+commitmentInfo.CommitmentIndex].SetRandom(); err != nil { // Commitment injection constraint has qcp = 0. Safe to use for blinding.
		return err
	}
	if _, err = committedValues[offset+s.spr.GetNbConstraints()-1].SetRandom(); err != nil { // Last constraint has qcp = 0. Safe to use for blinding
		return err
	}
	s.cCommitments[commDepth] = iop.NewPolynomial(&committedValues, iop.Form{Basis: iop.Lagrange, Layout: iop.Regular})

	// GPU-accelerated commitment via MSM
	s.proof.Bsb22Commitments[commDepth], err = gpuCommit(committedValues, s.pk.KzgLagrange.G1, s.device, s.pk)
	if err != nil {
		return err
	}

	s.htfFunc.Write(s.proof.Bsb22Commitments[commDepth].Marshal())
	hashBts := s.htfFunc.Sum(nil)
	s.htfFunc.Reset()
	nbBuf := fr.Bytes
	if s.htfFunc.Size() < fr.Bytes {
		nbBuf = s.htfFunc.Size()
	}
	res.SetBytes(hashBts[:nbBuf])
	res.BigInt(outs[0])

	return nil
}

// -------------------------------------------------------------------------
// solveConstraints
// -------------------------------------------------------------------------

func (s *instance) solveConstraints() error {
	_solution, err := s.spr.Solve(s.fullWitness, s.opt.SolverOpts...)
	if err != nil {
		return err
	}
	solution := _solution.(*cs.SparseR1CSSolution)
	evaluationLDomainSmall := []fr.Element(solution.L)
	evaluationRDomainSmall := []fr.Element(solution.R)
	evaluationODomainSmall := []fr.Element(solution.O)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		s.x[id_L] = iop.NewPolynomial(&evaluationLDomainSmall, iop.Form{Basis: iop.Lagrange, Layout: iop.Regular})
		wg.Done()
	}()
	go func() {
		s.x[id_R] = iop.NewPolynomial(&evaluationRDomainSmall, iop.Form{Basis: iop.Lagrange, Layout: iop.Regular})
		wg.Done()
	}()

	s.x[id_O] = iop.NewPolynomial(&evaluationODomainSmall, iop.Form{Basis: iop.Lagrange, Layout: iop.Regular})

	wg.Wait()

	// commit to l, r, o and add blinding factors
	if err := s.commitToLRO(); err != nil {
		return err
	}
	close(s.chLRO)
	return nil
}

// -------------------------------------------------------------------------
// commitToLRO - GPU-accelerated MSMs for L, R, O commitments
// -------------------------------------------------------------------------

func (s *instance) commitToLRO() error {
	fmt.Println("[ICICLE-DBG] commitToLRO: waiting for chbp...")
	// wait for blinding polynomials to be initialized or context to be done
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chbp:
	}
	fmt.Println("[ICICLE-DBG] commitToLRO: chbp received, starting MSMs...")

	n := int(s.domain0.Cardinality)
	nbPublic := len(s.spr.Public)
	offset := nbPublic + s.spr.GetNbConstraints()

	// s0 = witness[0] = first public input
	wWitness, ok := s.fullWitness.Vector().(fr.Vector)
	if !ok {
		return witness.ErrInvalidWitness
	}
	s0 := wWitness[0]

	// correctionPoint = s0 * [1]_1 = s0 * Kzg.G1[0]
	var s0BigInt big.Int
	s0.BigInt(&s0BigInt)
	var correctionPoint curve.G1Affine
	correctionPoint.ScalarMultiplication(&s.pk.Kzg.G1[0], &s0BigInt)

	// L, R, O commitments — parallel GPU MSMs using the Groth16 pattern:
	// One parent RunOnDevice establishes the device context, then nested
	// RunOnDevice calls run concurrently with async streams inside it.
	fmt.Println("[ICICLE-DBG] commitToLRO: parallel nested RunOnDevice MSMs for L, R, O...")

	// Prepare coefficients: subtract s0 before MSM, restore after
	coeffsL := s.x[id_L].Coefficients()
	coeffsR := s.x[id_R].Coefficients()
	coeffsO := s.x[id_O].Coefficients()
	for i := 0; i < offset; i++ {
		coeffsL[i].Sub(&coeffsL[i], &s0)
	}
	for i := nbPublic; i < offset; i++ {
		coeffsR[i].Sub(&coeffsR[i], &s0)
		coeffsO[i].Sub(&coeffsO[i], &s0)
	}

	var lroResults [3]curve.G1Jac
	var lroErr error

	parentDone := make(chan struct{})
	icicle_runtime.RunOnDevice(s.device, func(args ...any) {
		defer close(parentDone)

		chL := make(chan error, 1)
		chR := make(chan error, 1)
		chO := make(chan error, 1)

		// Nested RunOnDevice calls — concurrent, inheriting parent device context
		icicle_runtime.RunOnDevice(s.device, func(args ...any) {
			fmt.Println("[ICICLE-DBG] commitToLRO: L MSM starting...")
			cfg := icicle_msm.GetDefaultMSMConfig()
			cfg.AreBasesMontgomeryForm = true
			cfg.AreScalarsMontgomeryForm = true
			stream, _ := icicle_runtime.CreateStream()
			cfg.StreamHandle = stream
			cfg.IsAsync = true

			scalarsHost := icicle_core.HostSliceFromElements(coeffsL[:offset])
			basesHost := icicle_core.HostSliceFromElements(s.pk.KzgLagrange.G1[:offset])
			res := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
			err := icicle_msm.Msm(scalarsHost, basesHost, &cfg, res)
			icicle_runtime.SynchronizeStream(stream)
			icicle_runtime.DestroyStream(stream)
			if err != icicle_runtime.Success {
				chL <- fmt.Errorf("L MSM: %s", err.AsString())
				return
			}
			lroResults[0] = g1ProjectiveToG1Jac(res[0])
			fmt.Println("[ICICLE-DBG] commitToLRO: L MSM done")
			chL <- nil
		})

		icicle_runtime.RunOnDevice(s.device, func(args ...any) {
			fmt.Println("[ICICLE-DBG] commitToLRO: R MSM starting...")
			cfg := icicle_msm.GetDefaultMSMConfig()
			cfg.AreBasesMontgomeryForm = true
			cfg.AreScalarsMontgomeryForm = true
			stream, _ := icicle_runtime.CreateStream()
			cfg.StreamHandle = stream
			cfg.IsAsync = true

			scalarsHost := icicle_core.HostSliceFromElements(coeffsR[nbPublic:offset])
			basesHost := icicle_core.HostSliceFromElements(s.pk.KzgLagrange.G1[nbPublic:offset])
			res := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
			err := icicle_msm.Msm(scalarsHost, basesHost, &cfg, res)
			icicle_runtime.SynchronizeStream(stream)
			icicle_runtime.DestroyStream(stream)
			if err != icicle_runtime.Success {
				chR <- fmt.Errorf("R MSM: %s", err.AsString())
				return
			}
			lroResults[1] = g1ProjectiveToG1Jac(res[0])
			fmt.Println("[ICICLE-DBG] commitToLRO: R MSM done")
			chR <- nil
		})

		icicle_runtime.RunOnDevice(s.device, func(args ...any) {
			fmt.Println("[ICICLE-DBG] commitToLRO: O MSM starting...")
			cfg := icicle_msm.GetDefaultMSMConfig()
			cfg.AreBasesMontgomeryForm = true
			cfg.AreScalarsMontgomeryForm = true
			stream, _ := icicle_runtime.CreateStream()
			cfg.StreamHandle = stream
			cfg.IsAsync = true

			scalarsHost := icicle_core.HostSliceFromElements(coeffsO[nbPublic:offset])
			basesHost := icicle_core.HostSliceFromElements(s.pk.KzgLagrange.G1[nbPublic:offset])
			res := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
			err := icicle_msm.Msm(scalarsHost, basesHost, &cfg, res)
			icicle_runtime.SynchronizeStream(stream)
			icicle_runtime.DestroyStream(stream)
			if err != icicle_runtime.Success {
				chO <- fmt.Errorf("O MSM: %s", err.AsString())
				return
			}
			lroResults[2] = g1ProjectiveToG1Jac(res[0])
			fmt.Println("[ICICLE-DBG] commitToLRO: O MSM done")
			chO <- nil
		})

		// Wait for all 3
		if e := <-chL; e != nil { lroErr = e; return }
		if e := <-chR; e != nil { lroErr = e; return }
		if e := <-chO; e != nil { lroErr = e; return }
	})
	<-parentDone

	if lroErr != nil {
		return lroErr
	}

	// Restore coefficients
	for i := 0; i < offset; i++ {
		coeffsL[i].Add(&coeffsL[i], &s0)
	}
	for i := nbPublic; i < offset; i++ {
		coeffsR[i].Add(&coeffsR[i], &s0)
		coeffsO[i].Add(&coeffsO[i], &s0)
	}

	// Apply correction and blinding
	for idx, bpIdx := range []int{id_Bl, id_Br, id_Bo} {
		var commitAffine curve.G1Affine
		commitAffine.FromJacobian(&lroResults[idx])
		commitAffine.Add(&commitAffine, &correctionPoint)
		cb := commitBlindingFactor(n, s.bp[bpIdx], s.pk.Kzg)
		s.proof.LRO[idx].Add(&commitAffine, &cb)
	}

	fmt.Println("[ICICLE-DBG] commitToLRO: done")
	return nil
}

// -------------------------------------------------------------------------
// completeQk
// -------------------------------------------------------------------------

func (s *instance) completeQk() error {
	qk := s.trace.Qk.Clone()
	qkCoeffs := qk.Coefficients()

	wWitness, ok := s.fullWitness.Vector().(fr.Vector)
	if !ok {
		return witness.ErrInvalidWitness
	}

	copy(qkCoeffs, wWitness[:len(s.spr.Public)])

	// wait for solver to be done
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chLRO:
	}

	for i := range s.commitmentInfo {
		qkCoeffs[s.spr.GetNbPublicVariables()+s.commitmentInfo[i].CommitmentIndex] = s.commitmentVal[i]
	}

	s.x[id_Qk] = qk
	close(s.chQk)

	return nil
}

// -------------------------------------------------------------------------
// initBlindingPolynomials
// -------------------------------------------------------------------------

func (s *instance) initBlindingPolynomials() error {
	s.bp[id_Bl] = getRandomPolynomial(order_blinding_L)
	s.bp[id_Br] = getRandomPolynomial(order_blinding_R)
	s.bp[id_Bo] = getRandomPolynomial(order_blinding_O)
	s.bp[id_Bz] = getRandomPolynomial(order_blinding_Z)
	close(s.chbp)
	return nil
}

// -------------------------------------------------------------------------
// Fiat-Shamir challenges
// -------------------------------------------------------------------------

func (s *instance) deriveGammaAndBeta() error {
	wWitness, ok := s.fullWitness.Vector().(fr.Vector)
	if !ok {
		return witness.ErrInvalidWitness
	}

	if err := bindPublicData(s.fs, "gamma", s.pk.Vk, wWitness[:len(s.spr.Public)]); err != nil {
		return err
	}

	// wait for LRO to be committed
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chLRO:
	}

	gamma, err := deriveRandomness(s.fs, "gamma", &s.proof.LRO[0], &s.proof.LRO[1], &s.proof.LRO[2])
	if err != nil {
		return err
	}

	bbeta, err := s.fs.ComputeChallenge("beta")
	if err != nil {
		return err
	}
	s.gamma = gamma
	s.beta.SetBytes(bbeta)

	close(s.chGammaBeta)

	return nil
}

func (s *instance) deriveAlpha() (err error) {
	alphaDeps := make([]*curve.G1Affine, len(s.proof.Bsb22Commitments)+1)
	for i := range s.proof.Bsb22Commitments {
		alphaDeps[i] = &s.proof.Bsb22Commitments[i]
	}
	alphaDeps[len(alphaDeps)-1] = &s.proof.Z
	s.alpha, err = deriveRandomness(s.fs, "alpha", alphaDeps...)
	return err
}

func (s *instance) deriveZeta() (err error) {
	s.zeta, err = deriveRandomness(s.fs, "zeta", &s.proof.H[0], &s.proof.H[1], &s.proof.H[2])
	return
}

// -------------------------------------------------------------------------
// commitToPolyAndBlinding - GPU-accelerated
// -------------------------------------------------------------------------

func (s *instance) commitToPolyAndBlinding(p, b *iop.Polynomial) (commit curve.G1Affine, err error) {
	commit, err = gpuCommit(p.Coefficients(), s.pk.KzgLagrange.G1, s.device, s.pk)
	if err != nil {
		return
	}

	// we add in the blinding contribution
	n := int(s.domain0.Cardinality)
	cb := commitBlindingFactor(n, b, s.pk.Kzg)
	commit.Add(&commit, &cb)

	return
}

// -------------------------------------------------------------------------
// buildRatioCopyConstraint
// -------------------------------------------------------------------------

func (s *instance) buildRatioCopyConstraint() (err error) {
	fmt.Println("[ICICLE-DBG] buildRatioCopyConstraint: waiting for chGammaBeta...")
	// wait for gamma and beta to be derived (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chGammaBeta:
	}
	fmt.Println("[ICICLE-DBG] buildRatioCopyConstraint: got chGammaBeta, building ratio...")

	s.x[id_Z], err = iop.BuildRatioCopyConstraint(
		[]*iop.Polynomial{
			s.x[id_L],
			s.x[id_R],
			s.x[id_O],
		},
		s.trace.S,
		s.beta,
		s.gamma,
		iop.Form{Basis: iop.Lagrange, Layout: iop.Regular},
		s.domain0,
	)
	if err != nil {
		return err
	}

	// commit to the blinded version of z
	fmt.Println("[ICICLE-DBG] buildRatioCopyConstraint: committing Z (GPU MSM)...")
	s.proof.Z, err = s.commitToPolyAndBlinding(s.x[id_Z], s.bp[id_Bz])
	fmt.Println("[ICICLE-DBG] buildRatioCopyConstraint: Z committed, closing chZ")

	close(s.chZ)

	return
}

// -------------------------------------------------------------------------
// computeQuotient
// -------------------------------------------------------------------------

func (s *instance) computeQuotient() (err error) {
	s.x[id_Ql] = s.trace.Ql
	s.x[id_Qr] = s.trace.Qr
	s.x[id_Qm] = s.trace.Qm
	s.x[id_Qo] = s.trace.Qo
	s.x[id_S1] = s.trace.S1
	s.x[id_S2] = s.trace.S2
	s.x[id_S3] = s.trace.S3

	for i := 0; i < len(s.commitmentInfo); i++ {
		s.x[id_Qci+2*i] = s.trace.Qcp[i]
	}

	n := s.domain0.Cardinality
	lone := make([]fr.Element, n)
	lone[0].SetOne()

	// wait for solver to be done
	fmt.Println("[ICICLE-DBG] computeQuotient: waiting for chLRO...")
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chLRO:
	}
	fmt.Println("[ICICLE-DBG] computeQuotient: got chLRO")

	for i := 0; i < len(s.commitmentInfo); i++ {
		s.x[id_Qci+2*i+1] = s.cCommitments[i]
	}

	// wait for Z to be committed or context done
	fmt.Println("[ICICLE-DBG] computeQuotient: waiting for chZ...")
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chZ:
	}
	fmt.Println("[ICICLE-DBG] computeQuotient: got chZ, deriving alpha...")

	// derive alpha
	if err = s.deriveAlpha(); err != nil {
		return err
	}

	// TODO complete waste of memory find another way to do that
	identity := make([]fr.Element, n)
	for i := 0; i < int(n); i++ {
		identity[i].SetUint64(uint64(i))
	}

	s.x[id_ZS] = s.x[id_Z].ShallowClone().Shift(1)

	fmt.Println("[ICICLE-DBG] computeQuotient: computing numerator (heavy CPU work)...")
	tNum := time.Now()
	numerator, err := s.computeNumerator()
	if err != nil {
		return err
	}
	fmt.Printf("[ICICLE-DBG] computeQuotient: numerator done in %v\n", time.Since(tNum))

	fmt.Println("[ICICLE-DBG] computeQuotient: dividing by ZH...")
	s.h, err = divideByZH(numerator, [2]*fft.Domain{s.domain0, s.domain1})
	if err != nil {
		return err
	}

	// commit to h - GPU-accelerated
	if err := s.commitToQuotient(s.h1(), s.h2(), s.h3()); err != nil {
		return err
	}

	if err := s.deriveZeta(); err != nil {
		return err
	}

	// wait for clean up tasks to be done
	fmt.Println("[ICICLE-DBG] computeQuotient: waiting for chRestoreLRO...")
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chRestoreLRO:
	}

	close(s.chH)

	return nil
}

// -------------------------------------------------------------------------
// commitToQuotient - GPU-accelerated
// -------------------------------------------------------------------------

func (s *instance) commitToQuotient(h1, h2, h3 []fr.Element) error {
	// Parallel GPU MSMs using nested RunOnDevice pattern (same as Groth16 computeH).
	fmt.Println("[ICICLE-DBG] commitToQuotient: parallel nested RunOnDevice MSMs for H[0],H[1],H[2]...")

	hSlices := [][]fr.Element{h1, h2, h3}
	var hResults [3]curve.G1Jac
	var hErr error

	parentDone := make(chan struct{})
	icicle_runtime.RunOnDevice(s.device, func(args ...any) {
		defer close(parentDone)

		channels := [3]chan error{
			make(chan error, 1),
			make(chan error, 1),
			make(chan error, 1),
		}

		for idx := 0; idx < 3; idx++ {
			idx := idx // capture
			icicle_runtime.RunOnDevice(s.device, func(args ...any) {
				fmt.Printf("[ICICLE-DBG] commitToQuotient: H[%d] MSM starting (n=%d)...\n", idx, len(hSlices[idx]))
				cfg := icicle_msm.GetDefaultMSMConfig()
				cfg.AreBasesMontgomeryForm = true
				cfg.AreScalarsMontgomeryForm = true
				stream, _ := icicle_runtime.CreateStream()
				cfg.StreamHandle = stream
				cfg.IsAsync = true

				scalarsHost := icicle_core.HostSliceFromElements(hSlices[idx])
				basesHost := icicle_core.HostSliceFromElements(s.pk.Kzg.G1[:len(hSlices[idx])])
				res := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
				err := icicle_msm.Msm(scalarsHost, basesHost, &cfg, res)
				icicle_runtime.SynchronizeStream(stream)
				icicle_runtime.DestroyStream(stream)
				if err != icicle_runtime.Success {
					channels[idx] <- fmt.Errorf("H[%d] MSM: %s", idx, err.AsString())
					return
				}
				hResults[idx] = g1ProjectiveToG1Jac(res[0])
				fmt.Printf("[ICICLE-DBG] commitToQuotient: H[%d] MSM done\n", idx)
				channels[idx] <- nil
			})
		}

		for i := 0; i < 3; i++ {
			if e := <-channels[i]; e != nil { hErr = e; return }
		}
	})
	<-parentDone

	if hErr != nil {
		return hErr
	}

	for idx := 0; idx < 3; idx++ {
		s.proof.H[idx].FromJacobian(&hResults[idx])
	}

	fmt.Println("[ICICLE-DBG] commitToQuotient: done")
	return nil
}

// -------------------------------------------------------------------------
// h1, h2, h3 quotient shards
// -------------------------------------------------------------------------

func (s *instance) h1() []fr.Element {
	var h1 []fr.Element
	if !s.opt.StatisticalZK {
		h1 = s.h.Coefficients()[:s.domain0.Cardinality+2]
	} else {
		h1 = make([]fr.Element, s.domain0.Cardinality+3)
		copy(h1, s.h.Coefficients()[:s.domain0.Cardinality+2])
		h1[s.domain0.Cardinality+2].Set(&s.quotientShardsRandomizers[0])
	}
	return h1
}

func (s *instance) h2() []fr.Element {
	var h2 []fr.Element
	if !s.opt.StatisticalZK {
		h2 = s.h.Coefficients()[s.domain0.Cardinality+2 : 2*(s.domain0.Cardinality+2)]
	} else {
		h2 = make([]fr.Element, s.domain0.Cardinality+3)
		copy(h2, s.h.Coefficients()[s.domain0.Cardinality+2:2*(s.domain0.Cardinality+2)])
		h2[0].Sub(&h2[0], &s.quotientShardsRandomizers[0])
		h2[s.domain0.Cardinality+2].Set(&s.quotientShardsRandomizers[1])
	}
	return h2
}

func (s *instance) h3() []fr.Element {
	var h3 []fr.Element
	if !s.opt.StatisticalZK {
		h3 = s.h.Coefficients()[2*(s.domain0.Cardinality+2) : 3*(s.domain0.Cardinality+2)]
	} else {
		h3 = make([]fr.Element, s.domain0.Cardinality+2)
		copy(h3, s.h.Coefficients()[2*(s.domain0.Cardinality+2):3*(s.domain0.Cardinality+2)])
		h3[0].Sub(&h3[0], &s.quotientShardsRandomizers[1])
	}
	return h3
}

// -------------------------------------------------------------------------
// openZ
// -------------------------------------------------------------------------

func (s *instance) openZ() (err error) {
	// wait for H to be committed and zeta to be derived (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chH:
	}
	var zetaShifted fr.Element
	zetaShifted.Mul(&s.zeta, &s.pk.Vk.Generator)
	s.blindedZ = getBlindedCoefficients(s.x[id_Z], s.bp[id_Bz])
	// open z at zeta
	s.proof.ZShiftedOpening, err = kzg.Open(s.blindedZ, zetaShifted, s.pk.Kzg)
	if err != nil {
		return err
	}
	close(s.chZOpening)
	return nil
}

// -------------------------------------------------------------------------
// computeLinearizedPolynomial - GPU-accelerated kzg.Commit replacement
// -------------------------------------------------------------------------

func (s *instance) computeLinearizedPolynomial() error {

	// wait for H to be committed and zeta to be derived (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chH:
	}

	qcpzeta := make([]fr.Element, len(s.commitmentInfo))
	var blzeta, brzeta, bozeta fr.Element
	var wg sync.WaitGroup
	wg.Add(3 + len(s.commitmentInfo))

	for i := 0; i < len(s.commitmentInfo); i++ {
		go func(i int) {
			qcpzeta[i] = s.trace.Qcp[i].Evaluate(s.zeta)
			wg.Done()
		}(i)
	}

	go func() {
		blzeta = evaluateBlinded(s.x[id_L], s.bp[id_Bl], s.zeta)
		wg.Done()
	}()

	go func() {
		brzeta = evaluateBlinded(s.x[id_R], s.bp[id_Br], s.zeta)
		wg.Done()
	}()

	go func() {
		bozeta = evaluateBlinded(s.x[id_O], s.bp[id_Bo], s.zeta)
		wg.Done()
	}()

	// wait for Z to be opened at zeta (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chZOpening:
	}
	bzuzeta := s.proof.ZShiftedOpening.ClaimedValue

	wg.Wait()

	s.linearizedPolynomial = s.innerComputeLinearizedPoly(
		blzeta,
		brzeta,
		bozeta,
		s.alpha,
		s.beta,
		s.gamma,
		s.zeta,
		bzuzeta,
		qcpzeta,
		s.blindedZ,
		coefficients(s.cCommitments),
		s.pk,
	)

	var err error
	// GPU-accelerated commitment of linearized polynomial
	s.linearizedPolynomialDigest, err = gpuCommit(s.linearizedPolynomial, s.pk.Kzg.G1, s.device, s.pk)
	if err != nil {
		return err
	}
	close(s.chLinearizedPolynomial)
	return nil
}

// -------------------------------------------------------------------------
// batchOpening
// -------------------------------------------------------------------------

func (s *instance) batchOpening() error {

	// wait for linearizedPolynomial to be computed (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return errContextDone
	case <-s.chLinearizedPolynomial:
	}

	polysQcp := coefficients(s.trace.Qcp)
	polysToOpen := make([][]fr.Element, 6+len(polysQcp))
	copy(polysToOpen[6:], polysQcp)

	polysToOpen[0] = s.linearizedPolynomial
	polysToOpen[1] = getBlindedCoefficients(s.x[id_L], s.bp[id_Bl])
	polysToOpen[2] = getBlindedCoefficients(s.x[id_R], s.bp[id_Br])
	polysToOpen[3] = getBlindedCoefficients(s.x[id_O], s.bp[id_Bo])
	polysToOpen[4] = s.trace.S1.Coefficients()
	polysToOpen[5] = s.trace.S2.Coefficients()

	digestsToOpen := make([]curve.G1Affine, len(s.pk.Vk.Qcp)+6)
	copy(digestsToOpen[6:], s.pk.Vk.Qcp)

	digestsToOpen[0] = s.linearizedPolynomialDigest
	digestsToOpen[1] = s.proof.LRO[0]
	digestsToOpen[2] = s.proof.LRO[1]
	digestsToOpen[3] = s.proof.LRO[2]
	digestsToOpen[4] = s.pk.Vk.S[0]
	digestsToOpen[5] = s.pk.Vk.S[1]

	var err error
	s.proof.BatchedProof, err = kzg.BatchOpenSinglePoint(
		polysToOpen,
		digestsToOpen,
		s.zeta,
		s.kzgFoldingHash,
		s.pk.Kzg,
		s.proof.ZShiftedOpening.ClaimedValue.Marshal(),
	)

	return err
}

// -------------------------------------------------------------------------
// computeNumerator - verbatim copy from CPU prover (no MSM calls)
// -------------------------------------------------------------------------

// computeLagrangeOneOnCoset computes 1/n (x**n-1)/(x-1) on coset*wi
func (s *instance) computeLagrangeOneOnCoset(cosetExpMinusOne fr.Element, index int) fr.Element {
	var res fr.Element
	res.Mul(&cosetExpMinusOne, &s.domain0.CardinalityInv).
		Mul(&res, &s.precomputedDenominators[index])
	return res
}

// evaluate the full set of constraints, all polynomials in x are back in
// canonical regular form at the end
func (s *instance) computeNumerator() (*iop.Polynomial, error) {
	// init vectors that are used multiple times throughout the computation
	n := s.domain0.Cardinality
	twiddles0 := make([]fr.Element, n)
	if n == 1 {
		// edge case
		twiddles0[0].SetOne()
	} else {
		twiddles, err := s.domain0.Twiddles()
		if err != nil {
			return nil, err
		}
		copy(twiddles0, twiddles[0])
		w := twiddles0[1]
		for i := len(twiddles[0]); i < len(twiddles0); i++ {
			twiddles0[i].Mul(&twiddles0[i-1], &w)
		}
	}

	// wait for chQk to be closed (or ctx.Done())
	select {
	case <-s.ctx.Done():
		return nil, errContextDone
	case <-s.chQk:
	}

	nbBsbGates := len(s.proof.Bsb22Commitments)

	gateConstraint := func(u ...fr.Element) fr.Element {

		var ic, tmp fr.Element

		ic.Mul(&u[id_Ql], &u[id_L])
		tmp.Mul(&u[id_Qr], &u[id_R])
		ic.Add(&ic, &tmp)
		tmp.Mul(&u[id_Qm], &u[id_L]).Mul(&tmp, &u[id_R])
		ic.Add(&ic, &tmp)
		tmp.Mul(&u[id_Qo], &u[id_O])
		ic.Add(&ic, &tmp).Add(&ic, &u[id_Qk])
		for i := 0; i < nbBsbGates; i++ {
			tmp.Mul(&u[id_Qci+2*i], &u[id_Qci+2*i+1])
			ic.Add(&ic, &tmp)
		}

		return ic
	}

	var cs, css fr.Element
	cs.Set(&s.domain1.FrMultiplicativeGen)
	css.Square(&cs)

	// stores the current coset shifter
	var coset fr.Element
	coset.SetOne()

	// cosetExponentiatedToNMinusOne stores <coset>^n-1
	var cosetExponentiatedToNMinusOne, one fr.Element
	one.SetOne()
	bn := big.NewInt(int64(n))

	orderingConstraint := func(index int, u ...fr.Element) fr.Element {

		gamma := s.gamma

		// ordering constraint
		var a, b, c, r, l, id fr.Element

		// evaluation of ID at coset*wi where i:=index
		id.Mul(&twiddles0[index], &coset).Mul(&id, &s.beta)

		a.Add(&gamma, &u[id_L]).Add(&a, &id)
		b.Mul(&id, &cs).Add(&b, &u[id_R]).Add(&b, &gamma)
		c.Mul(&id, &css).Add(&c, &u[id_O]).Add(&c, &gamma)
		r.Mul(&a, &b).Mul(&r, &c).Mul(&r, &u[id_Z])

		a.Add(&u[id_S1], &u[id_L]).Add(&a, &gamma)
		b.Add(&u[id_S2], &u[id_R]).Add(&b, &gamma)
		c.Add(&u[id_S3], &u[id_O]).Add(&c, &gamma)
		l.Mul(&a, &b).Mul(&l, &c).Mul(&l, &u[id_ZS])

		l.Sub(&l, &r)

		return l
	}

	localConstraint := func(index int, u ...fr.Element) fr.Element {
		// local constraint
		var res, lone fr.Element
		lone = s.computeLagrangeOneOnCoset(cosetExponentiatedToNMinusOne, index)
		res.SetOne()
		res.Sub(&u[id_Z], &res).Mul(&res, &lone)

		return res
	}

	rho := int(s.domain1.Cardinality / n)
	shifters := make([]fr.Element, rho)
	shifters[0].Set(&s.domain1.FrMultiplicativeGen)
	for i := 1; i < rho; i++ {
		shifters[i].Set(&s.domain1.Generator)
	}

	cosetTable, err := s.domain0.CosetTable()
	if err != nil {
		return nil, err
	}

	// init the result polynomial & buffer
	cres := make([]fr.Element, s.domain1.Cardinality)
	buf := make([]fr.Element, n)
	var wgBuf sync.WaitGroup

	allConstraints := func(index int, u ...fr.Element) fr.Element {

		// scale S1, S2, S3 by beta
		u[id_S1].Mul(&u[id_S1], &s.beta)
		u[id_S2].Mul(&u[id_S2], &s.beta)
		u[id_S3].Mul(&u[id_S3], &s.beta)

		// blind L, R, O, Z, ZS
		var y fr.Element
		y = s.bp[id_Bl].Evaluate(twiddles0[index])
		u[id_L].Add(&u[id_L], &y)
		y = s.bp[id_Br].Evaluate(twiddles0[index])
		u[id_R].Add(&u[id_R], &y)
		y = s.bp[id_Bo].Evaluate(twiddles0[index])
		u[id_O].Add(&u[id_O], &y)
		y = s.bp[id_Bz].Evaluate(twiddles0[index])
		u[id_Z].Add(&u[id_Z], &y)

		// ZS is shifted by 1; need to get correct twiddle
		y = s.bp[id_Bz].Evaluate(twiddles0[(index+1)%int(n)])
		u[id_ZS].Add(&u[id_ZS], &y)

		a := gateConstraint(u...)
		b := orderingConstraint(index, u...)
		c := localConstraint(index, u...)
		c.Mul(&c, &s.alpha).Add(&c, &b).Mul(&c, &s.alpha).Add(&c, &a)
		return c
	}

	// for the first iteration, the scalingVector is the coset table
	scalingVector := cosetTable
	scalingVectorRev := make([]fr.Element, len(cosetTable))
	copy(scalingVectorRev, cosetTable)
	fft.BitReverse(scalingVectorRev) //nolint:staticcheck // method is backwards compatible

	// pre-computed to compute the bit reverse index
	// of the result polynomial
	m := uint64(s.domain1.Cardinality)
	mm := uint64(64 - bits.TrailingZeros64(m))

	s.precomputedDenominators = make([]fr.Element, s.domain0.Cardinality)
	bufBatchInvert := make([]fr.Element, s.domain0.Cardinality)

	for i := 0; i < rho; i++ {

		coset.Mul(&coset, &shifters[i])
		cosetExponentiatedToNMinusOne.Exp(coset, bn).
			Sub(&cosetExponentiatedToNMinusOne, &one)

		for j := 0; j < int(s.domain0.Cardinality); j++ {
			s.precomputedDenominators[j].
				Mul(&coset, &twiddles0[j]).
				Sub(&s.precomputedDenominators[j], &one)
		}
		batchInvert(s.precomputedDenominators, bufBatchInvert)

		// bl <- bl *( (s*wi)^n-1 )
		for _, q := range s.bp {
			cq := q.Coefficients()
			acc := cosetExponentiatedToNMinusOne
			for j := 0; j < len(cq); j++ {
				cq[j].Mul(&cq[j], &acc)
				acc.Mul(&acc, &shifters[i])
			}
		}
		if i == 1 {
			// we have to update the scalingVector; instead of scaling by
			// cosets we scale by the twiddles of the large domain.
			w := s.domain1.Generator
			scalingVector = make([]fr.Element, n)
			fft.BuildExpTable(w, scalingVector)

			// reuse memory
			copy(scalingVectorRev, scalingVector)
			fft.BitReverse(scalingVectorRev) //nolint:staticcheck // method is backwards compatible
		}

		// we do **a lot** of FFT here, but on the small domain.
		batchApply(s.x, func(p *iop.Polynomial) {
			nbTasks := calculateNbTasks(len(s.x)-1) * 2
			// shift polynomials to be in the correct coset
			p.ToCanonical(s.domain0, nbTasks)

			// scale by shifter[i]
			var w []fr.Element
			if p.Layout == iop.Regular {
				w = scalingVector
			} else {
				w = scalingVectorRev
			}

			cp := p.Coefficients()
			utils.Parallelize(len(cp), func(start, end int) {
				for j := start; j < end; j++ {
					cp[j].Mul(&cp[j], &w[j])
				}
			}, nbTasks)

			// fft in the correct coset
			p.ToLagrange(s.domain0, nbTasks).ToRegular()
		})

		wgBuf.Wait()

		if _, err := iop.Evaluate(
			allConstraints,
			buf,
			iop.Form{Basis: iop.Lagrange, Layout: iop.Regular},
			s.x...,
		); err != nil {
			return nil, err
		}
		wgBuf.Add(1)
		go func(i int) {
			for j := 0; j < int(n); j++ {
				// we build the polynomial in bit reverse order
				cres[bits.Reverse64(uint64(rho*j+i))>>mm] = buf[j]
			}
			wgBuf.Done()
		}(i)

		cosetExponentiatedToNMinusOne.
			Inverse(&cosetExponentiatedToNMinusOne)
		// bl <- bl *( (s*wi)^n-1 )**-1
		for _, q := range s.bp {
			cq := q.Coefficients()
			for j := 0; j < len(cq); j++ {
				cq[j].Mul(&cq[j], &cosetExponentiatedToNMinusOne)
			}
		}
	}

	// scale everything back
	go func() {
		s.x[id_ZS] = nil
		s.x[id_Qk] = nil

		var cs fr.Element
		cs.Set(&shifters[0])
		for i := 1; i < len(shifters); i++ {
			cs.Mul(&cs, &shifters[i])
		}
		cs.Inverse(&cs)

		batchApply(s.x, func(p *iop.Polynomial) {
			if p == nil {
				return
			}
			p.ToCanonical(s.domain0, 8).ToRegular()
			scalePowers(p, cs)
		})

		for _, q := range s.bp {
			scalePowers(q, cs)
		}

		close(s.chRestoreLRO)
	}()

	// ensure all the goroutines are done
	wgBuf.Wait()

	res := iop.NewPolynomial(&cres, iop.Form{Basis: iop.LagrangeCoset, Layout: iop.BitReverse})

	return res, nil

}

// -------------------------------------------------------------------------
// innerComputeLinearizedPoly - verbatim from CPU (no MSM calls)
// -------------------------------------------------------------------------

// innerComputeLinearizedPoly computes the linearized polynomial in canonical basis.
func (s *instance) innerComputeLinearizedPoly(lZeta, rZeta, oZeta, alpha, beta, gamma, zeta, zu fr.Element, qcpZeta, blindedZCanonical []fr.Element, pi2Canonical [][]fr.Element, pk *ProvingKey) []fr.Element {

	// l(z)r(z)
	var rl fr.Element
	rl.Mul(&rZeta, &lZeta)

	var s1, s2 fr.Element
	chS1 := make(chan struct{}, 1)
	go func() {
		s1 = s.trace.S1.Evaluate(zeta)
		s1.Mul(&s1, &beta).Add(&s1, &lZeta).Add(&s1, &gamma)
		close(chS1)
	}()

	tmp := s.trace.S2.Evaluate(zeta)
	tmp.Mul(&tmp, &beta).Add(&tmp, &rZeta).Add(&tmp, &gamma)
	<-chS1
	s1.Mul(&s1, &tmp).Mul(&s1, &zu).Mul(&s1, &beta).Mul(&s1, &alpha)

	var uzeta, uuzeta fr.Element
	uzeta.Mul(&zeta, &pk.Vk.CosetShift)
	uuzeta.Mul(&uzeta, &pk.Vk.CosetShift)

	s2.Mul(&beta, &zeta).Add(&s2, &lZeta).Add(&s2, &gamma)
	tmp.Mul(&beta, &uzeta).Add(&tmp, &rZeta).Add(&tmp, &gamma)
	s2.Mul(&s2, &tmp)
	tmp.Mul(&beta, &uuzeta).Add(&tmp, &oZeta).Add(&tmp, &gamma)
	s2.Mul(&s2, &tmp)
	s2.Neg(&s2).Mul(&s2, &alpha)

	// Z_h(z), z^{n+2}, L_1(z)*alpha^2*Z
	var zhZeta, zetaNPlusTwo, alphaSquareLagrangeZero, one, den, frNbElmt fr.Element
	one.SetOne()
	nbElmt := int64(s.domain0.Cardinality)
	alphaSquareLagrangeZero.Set(&zeta).Exp(alphaSquareLagrangeZero, big.NewInt(nbElmt))
	zetaNPlusTwo.Mul(&alphaSquareLagrangeZero, &zeta).Mul(&zetaNPlusTwo, &zeta)
	alphaSquareLagrangeZero.Sub(&alphaSquareLagrangeZero, &one)
	zhZeta.Set(&alphaSquareLagrangeZero)
	frNbElmt.SetUint64(uint64(nbElmt))
	den.Sub(&zeta, &one).Inverse(&den)
	alphaSquareLagrangeZero.Mul(&alphaSquareLagrangeZero, &den).
		Mul(&alphaSquareLagrangeZero, &alpha).
		Mul(&alphaSquareLagrangeZero, &alpha).
		Mul(&alphaSquareLagrangeZero, &s.domain0.CardinalityInv)

	s3canonical := s.trace.S3.Coefficients()

	s.trace.Qk.ToCanonical(s.domain0).ToRegular()

	h1 := s.h1()
	h2 := s.h2()
	h3 := s.h3()

	utils.Parallelize(len(blindedZCanonical), func(start, end int) {

		cql := s.trace.Ql.Coefficients()
		cqr := s.trace.Qr.Coefficients()
		cqm := s.trace.Qm.Coefficients()
		cqo := s.trace.Qo.Coefficients()
		cqk := s.trace.Qk.Coefficients()

		var t, t0, t1 fr.Element

		for i := start; i < end; i++ {
			t.Mul(&blindedZCanonical[i], &s2)
			if i < len(s3canonical) {
				t0.Mul(&s3canonical[i], &s1)
				t.Add(&t, &t0)
			}
			if i < len(cqm) {
				t1.Mul(&cqm[i], &rl)
				t.Add(&t, &t1)
				t0.Mul(&cql[i], &lZeta)
				t.Add(&t, &t0)
				t0.Mul(&cqr[i], &rZeta)
				t.Add(&t, &t0)
				t0.Mul(&cqo[i], &oZeta)
				t.Add(&t, &t0)
				t.Add(&t, &cqk[i])
				for j := range qcpZeta {
					t0.Mul(&pi2Canonical[j][i], &qcpZeta[j])
					t.Add(&t, &t0)
				}
			}

			t0.Mul(&blindedZCanonical[i], &alphaSquareLagrangeZero)
			blindedZCanonical[i].Add(&t, &t0)

			if i < len(h3) {
				t.Mul(&h3[i], &zetaNPlusTwo).
					Add(&t, &h2[i]).
					Mul(&t, &zetaNPlusTwo).
					Add(&t, &h1[i]).
					Mul(&t, &zhZeta)
				blindedZCanonical[i].Sub(&blindedZCanonical[i], &t)
			} else {
				if s.opt.StatisticalZK {
					t.Mul(&h2[i], &zetaNPlusTwo).
						Add(&t, &h1[i]).
						Mul(&t, &zhZeta)
					blindedZCanonical[i].Sub(&blindedZCanonical[i], &t)
				}
			}
		}
	})

	return blindedZCanonical
}

// -------------------------------------------------------------------------
// Helper functions (copied from CPU prover - not exported there)
// -------------------------------------------------------------------------

// batchInvert modifies in place vec, with vec[i]<-vec[i]^{-1}, using
// the Montgomery batch inversion trick.
func batchInvert(vec, buf []fr.Element) {
	copy(buf, vec)
	for i := 1; i < len(vec); i++ {
		vec[i].Mul(&vec[i], &vec[i-1])
	}
	acc := vec[len(vec)-1]
	acc.Inverse(&acc)
	for i := len(vec) - 1; i > 0; i-- {
		vec[i].Mul(&acc, &vec[i-1])
		acc.Mul(&acc, &buf[i])
	}
	vec[0].Set(&acc)
}

func calculateNbTasks(n int) int {
	nbAvailableCPU := runtime.NumCPU() - n
	if nbAvailableCPU < 0 {
		nbAvailableCPU = 1
	}
	nbTasks := 1 + (nbAvailableCPU / n)
	return nbTasks
}

// batchApply executes fn on all polynomials in x except x[id_ZS] in parallel.
func batchApply(x []*iop.Polynomial, fn func(*iop.Polynomial)) {
	var wg sync.WaitGroup
	for i := 0; i < len(x); i++ {
		if i == id_ZS {
			continue
		}
		wg.Add(1)
		go func(i int) {
			fn(x[i])
			wg.Done()
		}(i)
	}
	wg.Wait()
}

// p <- <p, (1, w, .., w^n) >
// p is supposed to be in canonical form
func scalePowers(p *iop.Polynomial, w fr.Element) {
	var acc fr.Element
	acc.SetOne()
	cp := p.Coefficients()
	for i := 0; i < p.Size(); i++ {
		cp[i].Mul(&cp[i], &acc)
		acc.Mul(&acc, &w)
	}
}

func evaluateBlinded(p, bp *iop.Polynomial, zeta fr.Element) fr.Element {
	n := big.NewInt(int64(p.Size()))

	var pEvaluatedAtZeta fr.Element

	chP := make(chan struct{}, 1)
	go func() {
		pEvaluatedAtZeta = p.Evaluate(zeta)
		close(chP)
	}()

	bpEvaluatedAtZeta := bp.Evaluate(zeta)

	var t fr.Element
	one := fr.One()
	t.Exp(zeta, n).Sub(&t, &one)
	bpEvaluatedAtZeta.Mul(&bpEvaluatedAtZeta, &t)

	<-chP
	pEvaluatedAtZeta.Add(&pEvaluatedAtZeta, &bpEvaluatedAtZeta)

	return pEvaluatedAtZeta
}

// /!\ modifies the size
func getBlindedCoefficients(p, bp *iop.Polynomial) []fr.Element {
	cp := p.Coefficients()
	cbp := bp.Coefficients()
	cp = append(cp, cbp...)
	for i := 0; i < len(cbp); i++ {
		cp[i].Sub(&cp[i], &cbp[i])
	}
	return cp
}

// commits to a polynomial of the form b*(X^n-1) where b is of small degree
func commitBlindingFactor(n int, b *iop.Polynomial, key kzg.ProvingKey) curve.G1Affine {
	cp := b.Coefficients()
	np := b.Size()

	// lo
	var tmp curve.G1Affine
	tmp.MultiExp(key.G1[:np], cp, ecc.MultiExpConfig{})

	// hi
	var res curve.G1Affine
	res.MultiExp(key.G1[n:n+np], cp, ecc.MultiExpConfig{})
	res.Sub(&res, &tmp)
	return res
}

// return a random polynomial of degree n, if n==-1 cancel the blinding
func getRandomPolynomial(n int) *iop.Polynomial {
	var a []fr.Element
	if n == -1 {
		a = make([]fr.Element, 1)
		a[0].SetZero()
	} else {
		a = make([]fr.Element, n+1)
		for i := 0; i <= n; i++ {
			a[i].SetRandom()
		}
	}
	res := iop.NewPolynomial(&a, iop.Form{
		Basis: iop.Canonical, Layout: iop.Regular})
	return res
}

func coefficients(p []*iop.Polynomial) [][]fr.Element {
	res := make([][]fr.Element, len(p))
	for i, pI := range p {
		res[i] = pI.Coefficients()
	}
	return res
}

// divideByZH
// The input must be in LagrangeCoset.
// The result is in Canonical Regular. (in place using a)
func divideByZH(a *iop.Polynomial, domains [2]*fft.Domain) (*iop.Polynomial, error) {
	smallDomain, bigDomain := domains[0], domains[1]
	if smallDomain == nil || bigDomain == nil {
		return nil, errors.New("invalid domain")
	}
	if smallDomain.Cardinality == 0 || bigDomain.Cardinality == 0 {
		return nil, errors.New("invalid domain cardinality")
	}
	if bigDomain.Cardinality%smallDomain.Cardinality != 0 {
		return nil, errors.New("invalid domain ratio")
	}

	if a.Basis != iop.LagrangeCoset || a.Layout != iop.BitReverse {
		return nil, errors.New("invalid form")
	}

	xnMinusOneInverseLagrangeCoset := evaluateXnMinusOneDomainBigCoset(domains)
	rho := int(bigDomain.Cardinality / smallDomain.Cardinality)

	r := a.Coefficients()
	n := uint64(len(r))
	nn := uint64(64 - bits.TrailingZeros64(n))

	utils.Parallelize(len(r), func(start, end int) {
		for i := start; i < end; i++ {
			iRev := bits.Reverse64(uint64(i)) >> nn
			r[i].Mul(&r[i], &xnMinusOneInverseLagrangeCoset[int(iRev)%rho])
		}
	})

	a.ToCanonical(bigDomain).ToRegular()

	return a, nil
}

// evaluateXnMinusOneDomainBigCoset evaluates X^m-1 on DomainBig coset
func evaluateXnMinusOneDomainBigCoset(domains [2]*fft.Domain) []fr.Element {

	rho := domains[1].Cardinality / domains[0].Cardinality

	res := make([]fr.Element, rho)

	expo := big.NewInt(int64(domains[0].Cardinality))
	res[0].Exp(domains[1].FrMultiplicativeGen, expo)

	var t fr.Element
	t.Exp(domains[1].Generator, expo)

	one := fr.One()

	for i := 1; i < int(rho); i++ {
		res[i].Mul(&res[i-1], &t)
		res[i-1].Sub(&res[i-1], &one)
	}
	res[len(res)-1].Sub(&res[len(res)-1], &one)

	res = fr.BatchInvert(res)

	return res
}

var errContextDone = errors.New("context done")

// -------------------------------------------------------------------------
// Fiat-Shamir helpers (copied from CPU verify.go - not exported)
// -------------------------------------------------------------------------

func bindPublicData(fs *fiatshamir.Transcript, challenge string, vk *plonk_bls12381.VerifyingKey, publicInputs []fr.Element) error {

	// permutation
	if err := fs.Bind(challenge, vk.S[0].Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.S[1].Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.S[2].Marshal()); err != nil {
		return err
	}

	// coefficients
	if err := fs.Bind(challenge, vk.Ql.Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.Qr.Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.Qm.Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.Qo.Marshal()); err != nil {
		return err
	}
	if err := fs.Bind(challenge, vk.Qk.Marshal()); err != nil {
		return err
	}
	for i := range vk.Qcp {
		if err := fs.Bind(challenge, vk.Qcp[i].Marshal()); err != nil {
			return err
		}
	}

	// public inputs
	for i := 0; i < len(publicInputs); i++ {
		if err := fs.Bind(challenge, publicInputs[i].Marshal()); err != nil {
			return err
		}
	}

	return nil
}

func deriveRandomness(fs *fiatshamir.Transcript, challenge string, points ...*curve.G1Affine) (fr.Element, error) {

	var buf [curve.SizeOfG1AffineUncompressed]byte
	var r fr.Element

	for _, p := range points {
		buf = p.RawBytes()
		if err := fs.Bind(challenge, buf[:]); err != nil {
			return r, err
		}
	}

	b, err := fs.ComputeChallenge(challenge)
	if err != nil {
		return r, err
	}
	r.SetBytes(b)
	return r, nil
}

// -------------------------------------------------------------------------
// GPU Helper Functions
// -------------------------------------------------------------------------

// projectiveToGnarkAffine converts an icicle projective point to gnark G1Affine.
func projectiveToGnarkAffine(p icicle_bls12381.Projective) *curve.G1Affine {
	px, _ := fp.LittleEndian.Element((*[fp.Bytes]byte)(p.X.ToBytesLittleEndian()))
	py, _ := fp.LittleEndian.Element((*[fp.Bytes]byte)(p.Y.ToBytesLittleEndian()))
	pz, _ := fp.LittleEndian.Element((*[fp.Bytes]byte)(p.Z.ToBytesLittleEndian()))

	var x, y, zInv fp.Element

	zInv.Inverse(&pz)
	x.Mul(&px, &zInv)
	y.Mul(&py, &zInv)

	return &curve.G1Affine{X: x, Y: y}
}

// g1ProjectiveToG1Jac converts an icicle projective point to gnark G1Jac.
func g1ProjectiveToG1Jac(p icicle_bls12381.Projective) curve.G1Jac {
	var p1 curve.G1Jac
	p1.FromAffine(projectiveToGnarkAffine(p))

	return p1
}

// loadG1 loads a G1 vector from host to device with Montgomery->Standard conversion.
func loadG1(hostSlice icicle_core.HostSlice[curve.G1Affine]) (icicle_core.DeviceSlice, error) {
	var deviceSlice icicle_core.DeviceSlice
	hostSlice.CopyToDevice(&deviceSlice, true)
	if err := icicle_bls12381.AffineFromMontgomery(deviceSlice); err != icicle_runtime.Success {
		deviceSlice.Free()
		return icicle_core.DeviceSlice{}, fmt.Errorf("convert from Montgomery: %s", err.AsString())
	}
	return deviceSlice, nil
}

// streamMsmG1 performs a GPU MSM on its own RunOnDevice goroutine with its own async stream.
// Safe to call concurrently from multiple goroutines — each gets an independent CUDA stream.
// Follows the same pattern as gnark's Groth16 icicle prover (lines 1412-1440 of bn254/icicle.go).
func streamMsmG1(scalars []fr.Element, bases []curve.G1Affine, device *icicle_runtime.Device) (curve.G1Jac, error) {
	if len(scalars) == 0 {
		return curve.G1Jac{}, nil
	}

	fmt.Printf("[ICICLE-DBG] streamMsmG1: n=%d\n", len(scalars))
	t := time.Now()

	var result curve.G1Jac
	done := make(chan error, 1)

	icicle_runtime.RunOnDevice(device, func(args ...any) {
		stream, streamErr := icicle_runtime.CreateStream()
		if streamErr != icicle_runtime.Success {
			done <- fmt.Errorf("create stream: %s", streamErr.AsString())
			return
		}
		defer icicle_runtime.DestroyStream(stream)

		cfg := icicle_msm.GetDefaultMSMConfig()
		cfg.IsAsync = true
		cfg.StreamHandle = stream

		scalarsHost := icicle_core.HostSliceFromElements(scalars)
		basesHost := icicle_core.HostSliceFromElements(bases)

		var scalarsDevice icicle_core.DeviceSlice
		scalarsHost.CopyToDeviceAsync(&scalarsDevice, stream, true)

		var basesDevice icicle_core.DeviceSlice
		basesHost.CopyToDeviceAsync(&basesDevice, stream, true)

		icicle_bls12381.FromMontgomery(scalarsDevice)
		icicle_bls12381.AffineFromMontgomery(basesDevice)

		var p icicle_bls12381.Projective
		var outDevice icicle_core.DeviceSlice
		outDevice.MallocAsync(p.Size(), 1, stream)

		err := icicle_msm.Msm(scalarsDevice, basesDevice, &cfg, outDevice)
		if err != icicle_runtime.Success {
			scalarsDevice.FreeAsync(stream)
			basesDevice.FreeAsync(stream)
			outDevice.FreeAsync(stream)
			done <- fmt.Errorf("icicle MSM: %s", err.AsString())
			return
		}

		outHost := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
		outHost.CopyFromDeviceAsync(&outDevice, stream)

		icicle_runtime.SynchronizeStream(stream)

		scalarsDevice.Free()
		basesDevice.Free()
		outDevice.Free()

		result = g1ProjectiveToG1Jac(outHost[0])
		done <- nil
	})

	if err := <-done; err != nil {
		return curve.G1Jac{}, err
	}
	fmt.Printf("[ICICLE-DBG] streamMsmG1: completed (n=%d) in %v\n", len(scalars), time.Since(t))
	runtime.KeepAlive(scalars)
	runtime.KeepAlive(bases)

	return result, nil
}

// msmG1 performs a GPU-accelerated MSM on G1 points (single MSM, synchronous).
// Uses async stream internally for proper GPU scheduling.
func msmG1(scalars []fr.Element, bases []curve.G1Affine, device *icicle_runtime.Device) (curve.G1Jac, error) {
	if len(scalars) == 0 {
		return curve.G1Jac{}, nil
	}

	fmt.Printf("[ICICLE-DBG] msmG1: n=%d\n", len(scalars))
	t := time.Now()

	var result curve.G1Jac
	msmDone := make(chan error, 1)

	icicle_runtime.RunOnDevice(device, func(args ...any) {
		stream, streamErr := icicle_runtime.CreateStream()
		if streamErr != icicle_runtime.Success {
			msmDone <- fmt.Errorf("create stream: %s", streamErr.AsString())
			return
		}
		defer icicle_runtime.DestroyStream(stream)

		cfg := icicle_msm.GetDefaultMSMConfig()
		cfg.IsAsync = true
		cfg.StreamHandle = stream

		scalarsHost := icicle_core.HostSliceFromElements(scalars)
		basesHost := icicle_core.HostSliceFromElements(bases)

		var scalarsDevice icicle_core.DeviceSlice
		scalarsHost.CopyToDeviceAsync(&scalarsDevice, stream, true)

		var basesDevice icicle_core.DeviceSlice
		basesHost.CopyToDeviceAsync(&basesDevice, stream, true)

		// Convert from Montgomery (async on stream)
		icicle_bls12381.FromMontgomery(scalarsDevice)
		icicle_bls12381.AffineFromMontgomery(basesDevice)

		var p icicle_bls12381.Projective
		var outDevice icicle_core.DeviceSlice
		outDevice.MallocAsync(p.Size(), 1, stream)

		err := icicle_msm.Msm(scalarsDevice, basesDevice, &cfg, outDevice)
		if err != icicle_runtime.Success {
			scalarsDevice.FreeAsync(stream)
			basesDevice.FreeAsync(stream)
			outDevice.FreeAsync(stream)
			msmDone <- fmt.Errorf("icicle MSM: %s", err.AsString())
			return
		}

		outHost := make(icicle_core.HostSlice[icicle_bls12381.Projective], 1)
		outHost.CopyFromDeviceAsync(&outDevice, stream)

		icicle_runtime.SynchronizeStream(stream)

		scalarsDevice.Free()
		basesDevice.Free()
		outDevice.Free()

		result = g1ProjectiveToG1Jac(outHost[0])
		msmDone <- nil
	})

	if err := <-msmDone; err != nil {
		return curve.G1Jac{}, err
	}
	fmt.Printf("[ICICLE-DBG] msmG1: completed (n=%d) in %v\n", len(scalars), time.Since(t))
	runtime.KeepAlive(scalars)
	runtime.KeepAlive(bases)

	return result, nil
}

// batchedMsmG1SharedBases performs a batched GPU MSM where all batches share the same bases.
// This is optimal for commitToLRO (L,R,O share KzgLagrange.G1) and commitToQuotient (H1,H2,H3 share Kzg.G1).
// scalarsSlices contains the scalar vectors for each batch (must all be same length).
// Returns one G1Jac result per batch.
func batchedMsmG1SharedBases(scalarsSlices [][]fr.Element, bases []curve.G1Affine, device *icicle_runtime.Device) ([]curve.G1Jac, error) {
	batchSize := len(scalarsSlices)
	if batchSize == 0 {
		return nil, nil
	}
	n := len(scalarsSlices[0])
	if n == 0 {
		return make([]curve.G1Jac, batchSize), nil
	}

	fmt.Printf("[ICICLE-DBG] batchedMsmG1: batchSize=%d, n=%d\n", batchSize, n)
	t := time.Now()

	results := make([]curve.G1Jac, batchSize)
	msmDone := make(chan error, 1)

	icicle_runtime.RunOnDevice(device, func(args ...any) {
		stream, streamErr := icicle_runtime.CreateStream()
		if streamErr != icicle_runtime.Success {
			msmDone <- fmt.Errorf("create stream: %s", streamErr.AsString())
			return
		}
		defer icicle_runtime.DestroyStream(stream)

		// Concatenate all scalar slices into one contiguous buffer
		allScalars := make([]fr.Element, n*batchSize)
		for i, s := range scalarsSlices {
			copy(allScalars[i*n:(i+1)*n], s)
		}

		cfg := icicle_msm.GetDefaultMSMConfig()
		cfg.IsAsync = true
		cfg.StreamHandle = stream
		cfg.BatchSize = int32(batchSize)
		cfg.ArePointsSharedInBatch = true // bases are shared across all batches

		scalarsHost := icicle_core.HostSliceFromElements(allScalars)
		basesHost := icicle_core.HostSliceFromElements(bases[:n])

		var scalarsDevice icicle_core.DeviceSlice
		scalarsHost.CopyToDeviceAsync(&scalarsDevice, stream, true)

		var basesDevice icicle_core.DeviceSlice
		basesHost.CopyToDeviceAsync(&basesDevice, stream, true)

		icicle_bls12381.FromMontgomery(scalarsDevice)
		icicle_bls12381.AffineFromMontgomery(basesDevice)

		var p icicle_bls12381.Projective
		var outDevice icicle_core.DeviceSlice
		outDevice.MallocAsync(p.Size(), batchSize, stream)

		err := icicle_msm.Msm(scalarsDevice, basesDevice, &cfg, outDevice)
		if err != icicle_runtime.Success {
			scalarsDevice.FreeAsync(stream)
			basesDevice.FreeAsync(stream)
			outDevice.FreeAsync(stream)
			msmDone <- fmt.Errorf("icicle batched MSM: %s", err.AsString())
			return
		}

		outHost := make(icicle_core.HostSlice[icicle_bls12381.Projective], batchSize)
		outHost.CopyFromDeviceAsync(&outDevice, stream)

		icicle_runtime.SynchronizeStream(stream)

		scalarsDevice.Free()
		basesDevice.Free()
		outDevice.Free()

		for i := 0; i < batchSize; i++ {
			results[i] = g1ProjectiveToG1Jac(outHost[i])
		}
		msmDone <- nil
	})

	if err := <-msmDone; err != nil {
		return nil, err
	}
	fmt.Printf("[ICICLE-DBG] batchedMsmG1: completed (batch=%d, n=%d) in %v\n", batchSize, n, time.Since(t))
	runtime.KeepAlive(scalarsSlices)
	runtime.KeepAlive(bases)

	return results, nil
}

// gpuCommit performs a GPU-accelerated KZG commitment: MSM of poly coefficients with SRS G1 points.
func gpuCommit(poly []fr.Element, srsG1 []curve.G1Affine, device *icicle_runtime.Device, pk *ProvingKey) (curve.G1Affine, error) {
	if len(poly) == 0 {
		return curve.G1Affine{}, nil
	}
	jac, err := msmG1(poly, srsG1[:len(poly)], device)
	if err != nil {
		return curve.G1Affine{}, err
	}
	var result curve.G1Affine
	result.FromJacobian(&jac)
	return result, nil
}

// gpuMSMAffine performs a GPU-accelerated MSM and returns G1Affine result.
func gpuMSMAffine(scalars []fr.Element, bases []curve.G1Affine, device *icicle_runtime.Device, pk *ProvingKey) (curve.G1Affine, error) {
	if len(scalars) == 0 {
		return curve.G1Affine{}, nil
	}
	jac, err := msmG1(scalars, bases, device)
	if err != nil {
		return curve.G1Affine{}, err
	}
	var result curve.G1Affine
	result.FromJacobian(&jac)
	return result, nil
}

// -------------------------------------------------------------------------
// setupDevicePointers - initializes GPU resources for the proving key
// -------------------------------------------------------------------------

func (pk *ProvingKey) setupDevicePointers(device *icicle_runtime.Device) error {
	pk.setupMu.Lock()
	defer pk.setupMu.Unlock()

	if pk.deviceInfo != nil {
		return nil
	}
	pk.deviceInfo = &deviceInfo{}

	// Initialize NTT domain (needed for future NTT acceleration)
	gen, err := fft.Generator(2 * pk.Vk.Size)
	if err != nil {
		return fmt.Errorf("get fft generator: %w", err)
	}

	genBits := gen.Bits()
	limbs := icicle_core.ConvertUint64ArrToUint32Arr(genBits[:])
	copy(pk.CosetGenerator[:], limbs[:fr.Limbs*2])
	var rouIcicle icicle_bls12381.ScalarField
	rouIcicle.FromLimbs(limbs)

	requestedDomainSize := pk.Vk.Size
	needDomainRelease := false
	needDomainInit := false

	nttDomainMu.Lock()
	defer nttDomainMu.Unlock()

	currentMax := nttDomainMaxByDevice[device.Id]
	if requestedDomainSize > currentMax {
		needDomainRelease = currentMax != 0
		nttDomainMaxByDevice[device.Id] = requestedDomainSize
		needDomainInit = true
	}

	if needDomainRelease {
		releaseDomain := make(chan struct{})
		icicle_runtime.RunOnDevice(device, func(args ...any) {
			if err := icicle_ntt.ReleaseDomain(); err != icicle_runtime.Success && err != icicle_runtime.ApiNotImplemented {
				panic(fmt.Sprintf("release ntt domain: %s", err.AsString()))
			}
			close(releaseDomain)
		})
		<-releaseDomain
	}

	var initDomain chan struct{}
	if needDomainInit {
		initDomain = make(chan struct{})
		icicle_runtime.RunOnDevice(device, func(args ...any) {
			if e := icicle_ntt.InitDomain(rouIcicle, icicle_core.GetDefaultNTTInitDomainConfig()); e != icicle_runtime.Success {
				panic(fmt.Sprintf("couldn't initialize domain: %s", e.AsString()))
			}
			close(initDomain)
		})
	}

	if initDomain != nil {
		<-initDomain
	}

	// Pin SRS vectors to GPU if requested
	if pk.PinToGPU {
		log := logger.Logger()
		log.Info().Msg("PinToGPU enabled - pre-loading PLONK SRS vectors to GPU memory")

		pinDone := make(chan struct{})
		icicle_runtime.RunOnDevice(device, func(args ...any) {
			defer close(pinDone)

			// Pin KzgLagrange.G1
			log.Debug().Msg("Pinning KzgLagrange.G1 to GPU")
			kzgLagG1Host := icicle_core.HostSliceFromElements(pk.KzgLagrange.G1)
			var err error
			pk.PinnedKzgLagrangeG1, err = loadG1(kzgLagG1Host)
			if err != nil {
				panic(fmt.Sprintf("pin KzgLagrange.G1: %v", err))
			}

			// Pin Kzg.G1
			log.Debug().Msg("Pinning Kzg.G1 to GPU")
			kzgG1Host := icicle_core.HostSliceFromElements(pk.Kzg.G1)
			pk.PinnedKzgG1, err = loadG1(kzgG1Host)
			if err != nil {
				panic(fmt.Sprintf("pin Kzg.G1: %v", err))
			}

			log.Info().Msg("All PLONK SRS vectors pinned to GPU successfully")
		})
		<-pinDone
	}

	return nil
}


