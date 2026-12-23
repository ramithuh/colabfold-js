/**
 * Nucleo (`nucleo1`, `nucleo_post_casp` v1.0.3, Apache 2.0) unit tests:
 * dialect flags, entity splitting (`entityKey: "chain"`), unknown nucleotide C1' rep atom,
 * dialect-scoped RNA & protein MSA merging, US-align RNA d0 & `ptm_rna`, template-free
 * loader cross-checks, and refusal on user-supplied templates.
 *
 * Runs purely on CPU with zero weight downloads.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  ALPHAFOLD3, DIALECTS, NUCLEO1, PROTENIX2, dialectFor, featuriserDialect,
} from "../shared/af3/dialect.js";
import { createConfidenceShaders } from "../webgpu/af3/confidence/confidence.js";
import { featuriseProtein } from "../shared/af3/featurise/featurise.js";
import { af3BatchFromA3m } from "../shared/af3/featurise/batch.js";
import { applyNucleoMsa, applyProtenixMsa } from "../shared/af3/featurise/family-msa.js";
import { mergeJobAlignments, mergeRowAlignedChainA3ms } from "../shared/input/chains.js";
import { contactMapWeights, templateWeights } from "../shared/af3/weights/weights.js";
import {
  applyConstraints, hasContactMap, packContactMapPairs, parseDotBracket,
} from "../shared/af3/featurise/constraints.js";
import {
  MAX_RNA_TEMPLATE_SLOTS, RNA_TEMPLATE_BINS, normalizeRnaTemplateSlots, packRnaTemplateSlot,
  rnaTemplateSlotFromStructure,
} from "../shared/af3/featurise/rna-template.js";
import { rnaTemplateEmbedding } from "../cpu/af3/trunk/template.js";
import { contactMapModule } from "../cpu/af3/trunk/contact-map.js";
import { runTrunk } from "../cpu/af3/trunk/trunk.js";
import { foldBatchWebGl2 } from "../webgl/af3/model/fold-batch.js";
import { MODEL_BUNDLES } from "../shared/bundles/manifests/index.js";
import { MANIFEST as NUCLEO1_MANIFEST } from "../shared/bundles/manifests/nucleo1.js";
import {
  af3TmScores, chainTmInfo, interfaceTmTerm, tmPerBinFor, tmScoreD0, tmScoreRnaD0, tmTermsFromLogits,
} from "../shared/heads/tm-score.js";
import { coordinateAtoms } from "../shared/heads/superpose-pdb.js";
import { confidenceJson } from "../fold/output/prediction-results.js";
import { foldAf3 } from "../fold/af3/model.js";

const MG_ION = {
  code: "MG",
  atoms: [{ name: "MG", element: 12, charge: 2, x: 0, y: 0, z: 0 }],
  bonds: [],
};

const SMALL_LIGAND = {
  code: "TST",
  atoms: [
    { name: "C1", element: 6, charge: 0, x: 0, y: 0, z: 0 },
    { name: "O1", element: 8, charge: 0, x: 1.4, y: 0, z: 0 },
    { name: "N1", element: 7, charge: 0, x: 2.1, y: 1.2, z: 0 },
  ],
  bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
};

describe("nucleo1 dialect and aliases", () => {
  it("resolves nucleo1 and nucleo_post_casp, and refuses bare nucleo", () => {
    assert.equal(dialectFor("nucleo1"), NUCLEO1);
    assert.equal(dialectFor("nucleo_post_casp"), NUCLEO1);
    assert.throws(() => dialectFor("nucleo"), /no AF3 dialect/);
  });

  it("carries verified overrides over PROTENIX2 and nulls leftover template flags", () => {
    assert.equal(NUCLEO1.pairInitFromSingle, true);
    assert.equal(NUCLEO1.recycleMcDropout, null);
    assert.equal(NUCLEO1.recycleMcDropoutOdds, null);
    assert.equal(NUCLEO1.entityKey, "chain");
    assert.equal(NUCLEO1.familyMsa, "nucleo");
    assert.equal(NUCLEO1.protenixUnpairedMsa, false);
    assert.equal(NUCLEO1.nucleicUnknownRepC1, true);
    assert.equal(NUCLEO1.targetDnClass, false);
    assert.equal(NUCLEO1.rnaPtm, true);
    assert.equal(NUCLEO1.defaultRecycles, 9);
    assert.equal(NUCLEO1.defaultSteps, 200);
    assert.equal("noTemplateEmbedder" in NUCLEO1, false);
    assert.equal(NUCLEO1.rnaTemplateEmbedder, true);
    assert.equal(NUCLEO1.contactMapModule, true);
    assert.equal(MODEL_BUNDLES.nucleo1.directory, "./model-nucleo1-cond-int5/");
    assert.equal(MODEL_BUNDLES.nucleo1.release, "nucleo1-cond-int5");
    assert.equal(Object.keys(NUCLEO1_MANIFEST.tensors).length, 484);
    assert.equal(NUCLEO1.constraintFamily, "nucleo");
    assert.equal(NUCLEO1.fusedTemplateEmbedder, false);
    assert.equal(NUCLEO1.fusedTemplateLayout, null);
    assert.equal(NUCLEO1.emptyTemplateAatype, null);
    assert.equal(NUCLEO1.emptyTemplateRestypeColumns, null);
    assert.equal(NUCLEO1.templateMeanOverAllSlots, false);
    assert.equal(NUCLEO1.templateResolvedOnly, false);
    assert.equal(NUCLEO1.templateUncoveredChainGap, false);
    assert.equal(NUCLEO1.protenixTemplateSlots, false);
    assert.equal(NUCLEO1.templateModified, null);
    // Inherited Protenix conventions stay intact
    assert.equal(NUCLEO1.swapTransposedBias, true);
    assert.equal(NUCLEO1.preSymmetrisedPde, true);
    assert.equal(NUCLEO1.protenixScores, true);
    assert.equal(NUCLEO1.padSingleCondUnknownDna, true);
    assert.equal(NUCLEO1.protenixDnClass, true);
    assert.equal(NUCLEO1.dedupeSelfMsa, false);
    assert.equal(NUCLEO1.mseResidue, "met");
    assert.equal(NUCLEO1.ligandResidueRestype, false);
    assert.equal(NUCLEO1.templateBoltzOffsets, false);
    assert.equal(NUCLEO1.msaNativeSample, true);
    const featDialect = featuriserDialect(NUCLEO1);
    assert.equal(featDialect.af3QueryOnlyPairing, true);
    assert.equal(featDialect.dnaUnknownMsaSlot, true);
  });

  it("gates rnaPtm strictly to NUCLEO1 and preserves undefined calls for non-Nucleo dialects", () => {
    for (const [name, dialect] of Object.entries(DIALECTS)) {
      if (name === "nucleo1") {
        assert.equal(dialect.rnaPtm, true);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, 200);
      } else {
        assert.equal(dialect.rnaPtm, false, `${name} must not enable rnaPtm`);
        assert.equal(undefined ?? dialect.defaultSteps ?? undefined, undefined,
          `${name} must resolve default calls to undefined, not null`);
      }
    }
    // Single-variant confidence shader: hasRnaTm=false adds no RNA code/blank line,
    // and hasRnaTm=true is independent of RNA length (no compile-time RNA_TM_PER_BIN table).
    const baseShape = {
      tokens: 16, pairChannels: 128, singleChannels: 384, targetFeatWidth: 447, dense: 24,
      preSymmetrisedPde: true, confidenceCaDgram: false, absentTerms: false, contactTable: false,
    };
    const offsets = {
      logitsLnScale: 0, logitsLnOffset: 128, paeLogitsLnScale: 256, paeLogitsLnOffset: 384,
      leftHalfDistanceLogits: 512, paeLogits: 1024, plddtLnScale: 1536, plddtLnOffset: 1920,
      resolvedLnScale: 2304, resolvedLnOffset: 2688, plddtLogits: 3072, experimentallyResolvedLogits: 4096,
      leftTargetFeat: 0, rightTargetFeat: 0, distogramFeat: 0, distanceFeat: 0,
    };
    const off = createConfidenceShaders({ ...baseShape, hasRnaTm: false }, offsets, offsets, 1e-5, "population", null);
    const on = createConfidenceShaders({ ...baseShape, hasRnaTm: true }, offsets, offsets, 1e-5, "population", null);
    assert.equal(off.pairHeads.includes("tm_rna"), false);
    assert.equal(off.pairHeads.includes("RNA_TM_PER_BIN"), false);
    assert.equal(off.pairHeads.includes("const TM_PER_BIN = array<f32, 64>(") && !off.pairHeads.includes(");\n\nconst W_LN_SCALE"), true,
      "non-RNA pairHeads shader must not inject a blank line before W_LN_SCALE");
    assert.equal(on.pairHeads.includes("rna_d0_sq"), true);
    assert.equal(on.pairHeads.includes("RNA_TM_PER_BIN"), false);
  });
});

describe("nucleo1 featurisation (entityKey, unknown N/DN, DNA, ligands, modified bases)", () => {
  it("splits identical polymer chains into distinct entities while keeping identical ligands grouped", () => {
    const batch = featuriseProtein("GGCCAAUU:GGCCAAUU", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "rna"],
      ligands: [MG_ION, MG_ION, SMALL_LIGAND],
    });
    // Chain 0 (tokens 0..7) and Chain 1 (tokens 8..15) have identical RNA sequences
    // yet must receive distinct entity_id and sym_id = 1 (1-based JS convention).
    assert.notEqual(batch.entityId[0], batch.entityId[8]);
    assert.equal(batch.symId[0], 1);
    assert.equal(batch.symId[8], 1);
    // The two MG ions (tokens 16 and 17) stay grouped in one entity with sym_id 1 and 2.
    assert.equal(batch.entityId[16], batch.entityId[17]);
    assert.equal(batch.symId[16], 1);
    assert.equal(batch.symId[17], 2);
    // The non-ion ligand (tokens 18..20) gets its own entity.
    assert.notEqual(batch.entityId[18], batch.entityId[16]);
    assert.equal(batch.entityId[18], batch.entityId[20]);
  });

  it("throws on an unknown entityKey instead of silently falling through", () => {
    assert.throws(
      () => featuriseProtein("GGCC", { chainKinds: ["rna"], entityKey: "bogus" }),
      /unknown entityKey/,
    );
  });

  it("uses C1' as representative atom for unknown N/DN under NUCLEO1 and keeps AF3/PROTENIX2 unchanged", () => {
    const nucRna = featuriseProtein("ANUG", { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    const pxRna = featuriseProtein("ANUG", { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    const nucDna = featuriseProtein("ANTG", { ...featuriserDialect(NUCLEO1), chainKinds: ["dna"] });
    const af3Dna = featuriseProtein("ANTG", { ...featuriserDialect(ALPHAFOLD3), chainKinds: ["dna"] });
    // Token 1 is internal N (C1' is slot 12 in RNA_CONFORMERS, slot 11 in DNA_CONFORMERS; P is slot 1).
    const slotOf = (b, tok) => Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;
    assert.equal(slotOf(nucRna, 1), 12, "NUCLEO1 RNA N rep atom must be C1' (slot 12)");
    assert.equal(slotOf(pxRna, 1), 1, "PROTENIX2 RNA N rep atom stays P (slot 1)");
    assert.equal(slotOf(nucDna, 1), 11, "NUCLEO1 DNA N rep atom must be C1' (slot 11)");
    assert.equal(slotOf(af3Dna, 1), 1, "AF3 DNA N rep atom stays P (slot 1)");
  });

  it("forwards nucleicUnknownRepC1 through af3BatchFromA3m for 5', internal, and 3' N/DN tokens", () => {
    const dna = "NACGNTACGTN";
    const rna = "NACGNUACGUN";
    const both = `${dna}:${rna}`;
    const slotOf = (b, tok) => Number(b.tokenAtomsToPseudoBeta.indices[tok]) - tok * b.dense;

    // Single DNA chain, single RNA chain, and combined DNA:RNA via af3BatchFromA3m (no A3M)
    for (const [name, dialect, dnaSlots, rnaSlots] of [
      ["NUCLEO1", NUCLEO1, [11, 11, 11], [12, 12, 12]],
      ["PROTENIX2", PROTENIX2, [0, 1, 1], [0, 1, 1]],
      ["ALPHAFOLD3", ALPHAFOLD3, [0, 1, 1], [0, 1, 1]],
    ]) {
      const bDna = af3BatchFromA3m(dna, null, { ...featuriserDialect(dialect), chainKinds: ["dna"] }).batch;
      const bRna = af3BatchFromA3m(rna, null, { ...featuriserDialect(dialect), chainKinds: ["rna"] }).batch;
      const bBoth = af3BatchFromA3m(both, null, { ...featuriserDialect(dialect), chainKinds: ["dna", "rna"] }).batch;

      assert.deepEqual([0, 4, 10].map((t) => slotOf(bDna, t)), dnaSlots, `${name} DNA N slots via af3BatchFromA3m`);
      assert.deepEqual([0, 4, 10].map((t) => slotOf(bRna, t)), rnaSlots, `${name} RNA N slots via af3BatchFromA3m`);
      assert.deepEqual(
        [0, 4, 10, 11, 15, 21].map((t) => slotOf(bBoth, t)),
        [...dnaSlots, ...rnaSlots],
        `${name} combined DNA:RNA N slots via af3BatchFromA3m`,
      );
    }

    // A3M-backed af3BatchFromA3m with msaColumnKinds preserves the exact same rep-atom selection
    const rnaA3m = `>query\n${rna}\n>hom1\nNACGAUACGUN\n`;
    const job = mergeJobAlignments({ unpaired: [null, rnaA3m], paired: [null, null] }, [dna, rna], ["dna", "rna"]);
    for (const [name, dialect, expected] of [
      ["NUCLEO1", NUCLEO1, [11, 11, 11, 12, 12, 12]],
      ["PROTENIX2", PROTENIX2, [0, 1, 1, 0, 1, 1]],
      ["ALPHAFOLD3", ALPHAFOLD3, [0, 1, 1, 0, 1, 1]],
    ]) {
      const bA3m = af3BatchFromA3m(both, job.alignment, {
        ...featuriserDialect(dialect),
        chainKinds: ["dna", "rna"],
        msaColumnKinds: job.msaColumnKinds,
      }).batch;
      assert.deepEqual(
        [0, 4, 10, 11, 15, 21].map((t) => slotOf(bA3m, t)),
        expected,
        `${name} A3M-backed DNA:RNA N slots via af3BatchFromA3m`,
      );
    }
  });

  it("featurises DNA and modified nucleotides cleanly under NUCLEO1", () => {
    const psu = {
      code: "PSU",
      chain: 0,
      position: 1,
      atoms: [
        { name: "P", element: 15, charge: 0, x: 0, y: 0, z: 0 },
        { name: "O5'", element: 8, charge: 0, x: 1.5, y: 0, z: 0 },
        { name: "C5'", element: 6, charge: 0, x: 2.5, y: 1.0, z: 0 },
        { name: "C4'", element: 6, charge: 0, x: 3.5, y: 0.5, z: 1.0 },
        { name: "O4'", element: 8, charge: 0, x: 4.5, y: 1.5, z: 1.0 },
        { name: "C1'", element: 6, charge: 0, x: 5.5, y: 0.5, z: 1.5 },
      ],
      bonds: [{ from: 0, to: 1, order: 1 }, { from: 1, to: 2, order: 1 }],
    };
    const batch = featuriseProtein("GUG:ATCG", {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "dna"],
      modifications: [psu],
    });
    // 2 unmodified RNA residues (G, G) + 6 atomised PSU tokens + 4 DNA residues (A, T, C, G) = 12 tokens.
    assert.equal(batch.tokens, 12, "G + 6-atom PSU + G + 4 DNA must produce exactly 12 tokens");
    assert.deepEqual(Array.from(batch.isRna), [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(batch.isDna), [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]);
  });
});

describe("dialect-scoped Nucleo MSA handling (RNA-only + single-protein paired merge)", () => {
  it("processes RNA-only A3M alignments under NUCLEO1 without changing PROTENIX2", () => {
    const seq = "GGGAAACCCUUU";
    const a3m = ">query\nGGGAAACCCUUU\n>hom1\nGGGA-ACCCUUU\n>hom1_dup\nGGGA-ACCCUUU\n>hom2\nGGGAAGCCCUUU\n";
    const nuc = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    const px = af3BatchFromA3m(seq, a3m, {
      ...featuriserDialect(PROTENIX2),
      chainKinds: ["rna"],
      msaColumnKinds: Array(seq.length).fill("rna"),
    }).batch;
    // Nucleo triggers applyNucleoMsa on RNA-only jobs and deduplicates hom1_dup:
    // 1 paired query placeholder + 3 unique unpaired rows = 4 rows; gap at pos 4 has frequency 1/3.
    assert.equal(nuc.sequences, 4);
    assert.equal(nuc.pairedRows, 1);
    assert.ok(Math.abs(nuc.profile[4 * 31 + 21] - 1 / 3) < 1e-6);
    assert.ok(Math.abs(nuc.profile[5 * 31 + 23] - 1 / 3) < 1e-6, "G (AF3 code 23) at pos 5 has 1/3 frequency");
    // Protenix-2 keeps its shipped behavior (applyProtenixMsa returns false on RNA-only, so hom1_dup stays: 5 rows, 1/2 gap freq).
    const testBatch = featuriseProtein(seq, { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] });
    assert.equal(applyProtenixMsa(testBatch, [{ sequence: seq, kind: "rna", paired: "", unpaired: a3m }]), false);
    assert.equal(px.sequences, 5);
    assert.ok(Math.abs(px.profile[4 * 31 + 21] - 0.5) < 1e-6);
  });

  it("merges paired rows AFTER unpaired rows on single-protein / homomer targets, and never on heteromers", () => {
    const seqA = "ACDEFGHIKLMN";
    const seqB = "QRSTVWYACDEF";
    const unpairedA = `>q\n${seqA}\n>u1\nACDEFGHIKLMQ\n`;
    const pairedA = `>q\n${seqA}\n>p1\nACDEFGHIKLMR\n`;
    const unpairedB = `>q\n${seqB}\n>ub1\nQRSTVWYACDEG\n`;
    const pairedB = `>q\n${seqB}\n>pb1\nQRSTVWYACDEH\n`;

    // 1) Single protein: Nucleo puts unpaired FIRST (u1 then p1); Protenix puts paired FIRST (p1 then u1).
    const bNucSingle = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    const bPxSingle = featuriseProtein(seqA, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxSingle, [{ sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA }]), true);
    // Row 0 is query (N=2), Row 1 is unpaired query or u1/p1 (pairedRows=1 is query row).
    // Last token index = 11: Q=5, R=1 in AA order ARNDCQEGHILKMFPSTWYV.
    // Check row 2 (first non-query unpaired row): Nucleo has u1 (Q=5), Protenix has p1 (R=1)!
    assert.equal(bNucSingle.msa[2 * 12 + 11], 5, "Nucleo single-protein merge puts unpaired row u1 (Q) before paired p1 (R)");
    assert.equal(bNucSingle.msa[3 * 12 + 11], 1, "Nucleo single-protein merge appends paired row p1 (R) after u1");
    assert.equal(bPxSingle.msa[2 * 12 + 11], 1, "Protenix msa_pair_as_unpair puts paired row p1 (R) first");
    assert.equal(bPxSingle.msa[3 * 12 + 11], 5, "Protenix puts unpaired row u1 (Q) after paired p1");

    // 2) Protein heteromer: Nucleo keeps paired rows OUT of unpaired profile; Protenix mixes paired into unpaired profile!
    const bNucHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bNucHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    const bPxHet = featuriseProtein(`${seqA}:${seqB}`, featuriserDialect(PROTENIX2));
    assert.equal(applyProtenixMsa(bPxHet, [
      { sequence: seqA, kind: "protein", paired: pairedA, unpaired: unpairedA },
      { sequence: seqB, kind: "protein", paired: pairedB, unpaired: unpairedB },
    ]), true);
    // Under Nucleo, unpaired profile for chain A token 11 sees ONLY [N, Q] -> R (index 1) has prob 0.0!
    // Under Protenix, msa_pair_as_unpair mixed p1 (R) into unpaired -> R has prob 1/3!
    assert.equal(bNucHet.profile[11 * 31 + 1], 0, "Nucleo heteromer profile excludes paired-only row R");
    assert.ok(Math.abs(bPxHet.profile[11 * 31 + 1] - 1 / 3) < 1e-6, "Protenix heteromer profile includes paired row R");

    // 3) Misfit paired MSA on single protein is safely ignored by Nucleo (not merged).
    const bMisfit = featuriseProtein(seqA, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bMisfit, [
      { sequence: seqA, kind: "protein", paired: ">wrong\nAAAAAAAAAAAA\n>p1\nACDEFGHIKLMR\n", unpaired: unpairedA },
    ]), true);
    assert.equal(bMisfit.profile[11 * 31 + 1], 0, "misfit paired block is not merged");
  });

  it("throws loudly when an RNA or mixed alignment is passed to af3BatchFromA3m without msaColumnKinds", () => {
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const prot = "MKKVLLVAGSTGIGKAAAKL";
    const rnaA3m = `>q\n${rna}\n>h1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n`;
    const protA3m = `>q\n${prot}\n>u1\nAKKVLLVAGSTGIGKAAAKL\n`;
    const mergedBoth = mergeRowAlignedChainA3ms([rnaA3m, protA3m], { anyLetter: true });

    // Pure RNA without msaColumnKinds must throw instead of silently ignoring RNA rows.
    assert.throws(
      () => af3BatchFromA3m(rna, rnaA3m, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] }),
      /wrong aligned length|msaColumnKinds/,
    );
    // Merged RNA+protein alignment without msaColumnKinds must throw instead of shifting columns.
    assert.throws(
      () => af3BatchFromA3m(`${rna}:${prot}`, mergedBoth, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "protein"] }),
      /wrong aligned length|msaColumnKinds/,
    );
    // Protein-only alignment on a protein+RNA or protein+ligand job without msaColumnKinds still works.
    const ok = af3BatchFromA3m(`${rna}:${prot}`, protA3m, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "protein"],
    }).batch;
    assert.equal(ok.sequences, 3);
    const okLig = af3BatchFromA3m(prot, protA3m, {
      ...featuriserDialect(NUCLEO1), ligands: [MG_ION],
    }).batch;
    assert.equal(okLig.sequences, 3);
  });

  it("deduplicates paired blocks and species-pairs unequal-depth UniProt heteromers as upstream Nucleo does", () => {
    const protA = "MKKVLLVAGSTGIGKAAAKL";
    const protB = "ACDEFGHIKLMNPQRSTVWY";
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const unpA = `>q\n${protA}\n>u1\nMKKVLIVAGSTGIGKAAARL\n`;
    const unpB = `>q\n${protB}\n>b1\nACDEFGHIKLMNPQRSTVWA\n`;
    const unpR = `>q\n${rna}\n>r1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n`;

    // Case 15b: duplicate paired rows per chain are deduplicated (first occurrence wins) before species pairing -> 4 rows.
    const dupPairA = `>q\n${protA}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12346|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n`;
    const dupPairB = `>q\n${protB}\n>sp|Q12345|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12347|B_MOUSE\nACDEFGHIKLMNPQRSTVWG\n`;
    const job15b = mergeJobAlignments(
      { unpaired: [unpA, unpB, unpR], paired: [dupPairA, dupPairB, null] },
      [protA, protB, rna],
      ["protein", "protein", "rna"],
    );
    const b15b = af3BatchFromA3m(`${protA}:${protB}:${rna}`, job15b.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein", "rna"], msaColumnKinds: job15b.msaColumnKinds,
    }).batch;
    assert.equal(b15b.sequences, 4, "duplicate paired rows must deduplicate to 4 total rows");
    assert.equal(b15b.pairedRows, 3);
    assert.equal(b15b.msa[1 * b15b.tokens + 0], 0);  // row 1: A_HUMAN (A=0)
    assert.equal(b15b.msa[2 * b15b.tokens + 0], 17); // row 2: A_MOUSE (W=17)

    // Case 16b: unequal depths (4 vs 3) and reversed species order with single-chain MOUSE -> 4 rows, MOUSE dropped.
    const unalPairA = `>q\n${protA}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12346|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n>sp|P12347|A_ECOLI\nFKKVLLVAGSTGIGKAAAKL\n`;
    const unalPairB = `>q\n${protB}\n>sp|Q12345|B_ECOLI\nACDEFGHIKLMNPQRSTVWF\n>sp|Q12346|B_HUMAN\nACDEFGHIKLMNPQRSTVWG\n`;
    const job16b = mergeJobAlignments(
      { unpaired: [unpA, unpB, unpR], paired: [unalPairA, unalPairB, null] },
      [protA, protB, rna],
      ["protein", "protein", "rna"],
    );
    const b16b = af3BatchFromA3m(`${protA}:${protB}:${rna}`, job16b.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein", "rna"], msaColumnKinds: job16b.msaColumnKinds,
    }).batch;
    assert.equal(b16b.sequences, 4, "unmatched MOUSE must be dropped, not pushed into unpaired");
    assert.equal(b16b.pairedRows, 3);
    // Row 1: HUMAN (log(1)+log(2) < log(3)+log(1)): chain A pos 0 = A (0), chain B pos 19 = G (7)
    assert.equal(b16b.msa[1 * b16b.tokens + 0], 0);
    assert.equal(b16b.msa[1 * b16b.tokens + 39], 7);
    // Row 2: ECOLI: chain A pos 0 = F (13), chain B pos 19 = F (13)
    assert.equal(b16b.msa[2 * b16b.tokens + 0], 13);
    assert.equal(b16b.msa[2 * b16b.tokens + 39], 13);
  });

  it("handles Stockholm '.' markers and trimmed trailing insertions consistently under NUCLEO1", () => {
    const rna = "GGCGUACU";
    const dotA3m = `>q\n${rna}\n>h_dot\nGG.CG..UACU\n>h_ins\nAGaCGUACU\n`;
    const bDirect = af3BatchFromA3m(rna, dotA3m, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], msaColumnKinds: Array(rna.length).fill("rna"),
    }).batch;
    const jobDot = mergeJobAlignments({ unpaired: [dotA3m], paired: [null] }, [rna], ["rna"]);
    const bJob = af3BatchFromA3m(rna, jobDot.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], msaColumnKinds: jobDot.msaColumnKinds,
    }).batch;
    assert.equal(bDirect.sequences, 4);
    assert.deepEqual(Array.from(bDirect.deletionMatrix), Array.from(bJob.deletionMatrix));
    // Matches upstream Nucleo MSACore.sequences_to_array: row 2 (h_dot) has del [0,0,1,0,2,0,0,0]
    assert.deepEqual(Array.from(bDirect.deletionMatrix.slice(2 * 8, 3 * 8)), [0, 0, 1, 0, 2, 0, 0, 0]);

    // Trailing lowercase insertions and '.' pads on chain 1 must not bleed onto chain 2 col 0 via mergeRowAlignedChainA3ms.
    const c1 = ">q\nGGCGACGA\n>h1\nUGCGACGAuuu\n>h2\nCGCGACGA..\n";
    const c2 = ">q\nCCAUGGCA\n>k1\nUCAUGGCA\n>k2\nGCAUGGCA\n";
    const merged = mergeRowAlignedChainA3ms([c1, c2], { anyLetter: true });
    const bNoBleed = af3BatchFromA3m("GGCGACGA:CCAUGGCA", merged, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "rna"], msaColumnKinds: Array(16).fill("rna"),
    }).batch;
    for (let r = 0; r < bNoBleed.sequences; r += 1) {
      assert.equal(bNoBleed.deletionMatrix[r * 16 + 8], 0, `row ${r} chain 2 col 0 must have 0 deletions`);
    }
  });

  it("builds 2 identical query rows on single-seq / query-only / homomer / protein+RNA+ligand inputs, 1 row on protein heteromers, and leaves non-Nucleo untouched", () => {
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const dna = "ACGTTGCANACGTTGC";
    const protA = "MKKVLLVAGSTGIGKAAAKL";
    const protB = "ACDEFGHIKLMNPQRSTVWY";
    const assertOneHotZeroDel = (b) => {
      const T = b.tokens;
      const RESTYPES = b.profile.length / T;
      assert.equal(b.deletionMatrix.every((v) => v === 0), true, "deletionMatrix must be all zeros");
      assert.equal(b.deletionMean.every((v) => v === 0), true, "deletionMean must be all zeros");
      assert.equal(b.msaMask.every((v) => v === 1), true, "msaMask must be all ones");
      for (let t = 0; t < T; t += 1) {
        const q = b.msa[t] === 31 ? 30 : b.msa[t];
        for (let k = 0; k < RESTYPES; k += 1) {
          assert.equal(b.profile[t * RESTYPES + k], k === q ? 1 : 0, `profile[${t}, ${k}] must be 1-hot(${q})`);
        }
      }
    };

    // 1) Single RNA no-MSA via af3BatchFromA3m (null & empty) AND direct featuriseProtein + applyNucleoMsa
    const rnaNoMsa = af3BatchFromA3m(rna, null, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] }).batch;
    const rnaEmpty = af3BatchFromA3m(rna, "", { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], msaColumnKinds: Array(rna.length).fill("rna") }).batch;
    const rnaDirect = featuriseProtein(rna, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    assert.equal(applyNucleoMsa(rnaDirect, [{ sequence: rna, kind: "rna", paired: "", unpaired: "" }]), true);
    for (const b of [rnaNoMsa, rnaEmpty, rnaDirect]) {
      assert.equal(b.sequences, 2);
      assert.equal(b.pairedRows, 1);
      assert.deepEqual(Array.from(b.msa.subarray(0, b.tokens)), Array.from(b.msa.subarray(b.tokens, 2 * b.tokens)));
      assertOneHotZeroDel(b);
    }

    // 2) Single DNA no-MSA -> 2 identical query rows, and DNA unknown N (index 8) uses MSA slot 31 (DN)
    const dnaNoMsa = af3BatchFromA3m(dna, null, { ...featuriserDialect(NUCLEO1), chainKinds: ["dna"] }).batch;
    assert.equal(dnaNoMsa.sequences, 2);
    assert.equal(dnaNoMsa.msa[8], 31, "DNA unknown N must map to MSA slot 31 (DN) under protenixDnClass");
    assert.equal(dnaNoMsa.msa[dnaNoMsa.tokens + 8], 31, "row 1 DNA unknown N must map to MSA slot 31 (DN)");
    assert.deepEqual(Array.from(dnaNoMsa.msa.subarray(0, dnaNoMsa.tokens)), Array.from(dnaNoMsa.msa.subarray(dnaNoMsa.tokens, 2 * dnaNoMsa.tokens)));
    assertOneHotZeroDel(dnaNoMsa);

    // 3) Single RNA query-only .a3m + ligands (9M6C style) via af3BatchFromA3m AND direct applyNucleoMsa
    const rnaQueryOnly = `>query\n${rna}\n`;
    const b9m6c = af3BatchFromA3m(rna, rnaQueryOnly, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      msaColumnKinds: Array(rna.length).fill("rna"),
      ligands: [SMALL_LIGAND, MG_ION],
    }).batch;
    const b9m6cDirect = featuriseProtein(rna, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      ligands: [SMALL_LIGAND, MG_ION],
    });
    assert.equal(applyNucleoMsa(b9m6cDirect, [{ sequence: rna, kind: "rna", paired: "", unpaired: rnaQueryOnly }]), true);
    for (const b of [b9m6c, b9m6cDirect]) {
      assert.equal(b.sequences, 2);
      assert.equal(b.tokens, rna.length + 4);
      assert.deepEqual(Array.from(b.msa.subarray(0, b.tokens)), Array.from(b.msa.subarray(b.tokens, 2 * b.tokens)));
      // Ligand columns (last 4 tokens) must be UNK (20) on BOTH row 0 and row 1
      for (let t = rna.length; t < b.tokens; t += 1) {
        assert.equal(b.msa[t], 20, `row 0 ligand token ${t} must be UNK (20)`);
        assert.equal(b.msa[b.tokens + t], 20, `row 1 ligand token ${t} must be UNK (20)`);
      }
      assertOneHotZeroDel(b);
    }

    // 3b) Query-only 1-seq .a3m with lowercase insertions preserves pxFeaturize deletions on row 1 and deletionMean
    const rnaIns = `>query\nggg${rna.slice(0, 3)}aa${rna.slice(3)}\n`;
    const bIns = af3BatchFromA3m(rna, rnaIns, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      msaColumnKinds: Array(rna.length).fill("rna"),
    }).batch;
    assert.equal(bIns.sequences, 2);
    assert.equal(bIns.deletionMatrix[0], 0);
    assert.equal(bIns.deletionMatrix[bIns.tokens + 0], 3);
    assert.equal(bIns.deletionMatrix[bIns.tokens + 3], 2);
    assert.equal(bIns.deletionMean[0], 3);
    assert.equal(bIns.deletionMean[3], 2);

    // 4) Protein + RNA + ligand no-MSA (9RVP / 9OBM style) via af3BatchFromA3m AND direct applyNucleoMsa
    const bProtRnaLig = af3BatchFromA3m(`${protA}:${rna}`, null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["protein", "rna"],
      ligands: [SMALL_LIGAND, MG_ION],
    }).batch;
    const bProtRnaLigDirect = featuriseProtein(`${protA}:${rna}`, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["protein", "rna"],
      ligands: [SMALL_LIGAND, MG_ION],
    });
    assert.equal(applyNucleoMsa(bProtRnaLigDirect, [
      { sequence: protA, kind: "protein", paired: "", unpaired: "" },
      { sequence: rna, kind: "rna", paired: "", unpaired: "" },
    ]), true);
    for (const b of [bProtRnaLig, bProtRnaLigDirect]) {
      assert.equal(b.sequences, 2);
      assert.deepEqual(Array.from(b.msa.subarray(0, b.tokens)), Array.from(b.msa.subarray(b.tokens, 2 * b.tokens)));
      for (let t = protA.length + rna.length; t < b.tokens; t += 1) {
        assert.equal(b.msa[t], 20);
        assert.equal(b.msa[b.tokens + t], 20);
      }
      assertOneHotZeroDel(b);
    }

    // 5) Homomers (2 identical proteins, 2 identical RNAs), no MSA -> sequences === 2
    const bProtHomo = af3BatchFromA3m(`${protA}:${protA}`, null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"],
    }).batch;
    const bRnaHomo = af3BatchFromA3m(`${rna}:${rna}`, null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "rna"],
    }).batch;
    for (const b of [bProtHomo, bRnaHomo]) {
      assert.equal(b.sequences, 2);
      assert.deepEqual(Array.from(b.msa.subarray(0, b.tokens)), Array.from(b.msa.subarray(b.tokens, 2 * b.tokens)));
      assertOneHotZeroDel(b);
    }

    // 6) 2 distinct protein chains heteromer no-MSA (and + RNA) -> sequences === 1 (needPairing === true)
    const bHetNoMsa = af3BatchFromA3m(`${protA}:${protB}`, null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"],
    }).batch;
    const bHetRnaNoMsa = af3BatchFromA3m(`${protA}:${protB}:${rna}`, null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein", "rna"],
    }).batch;
    const bHetDirect = featuriseProtein(`${protA}:${protB}`, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"],
    });
    assert.equal(applyNucleoMsa(bHetDirect, [
      { sequence: protA, kind: "protein", paired: "", unpaired: "" },
      { sequence: protB, kind: "protein", paired: "", unpaired: "" },
    ]), true);
    for (const b of [bHetNoMsa, bHetRnaNoMsa, bHetDirect]) {
      assert.equal(b.sequences, 1, "protein heteromer without MSA must have 1 row (cleanup_unpaired_features)");
      assert.equal(b.pairedRows, 1);
      assertOneHotZeroDel(b);
    }

    // 7) Mixed chain: Chain A protein real MSA (3 rows) + Chain B RNA no-MSA -> 4 rows, RNA backfilled to query
    const protA3m = `>q\n${protA}\n>u1\nAKKVLLVAGSTGIGKAAAKL\n>u2\nWKKVLLVAGSTGIGKAAAKL\n`;
    const jobMixedA = mergeJobAlignments({ unpaired: [protA3m, null], paired: [null, null] }, [protA, rna], ["protein", "rna"]);
    const bMixedA = af3BatchFromA3m(`${protA}:${rna}`, jobMixedA.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "rna"], msaColumnKinds: jobMixedA.msaColumnKinds,
    }).batch;
    assert.equal(bMixedA.sequences, 4);
    assert.equal(bMixedA.msa[2 * bMixedA.tokens + 0], 0);  // u1: A=0
    assert.equal(bMixedA.msa[3 * bMixedA.tokens + 0], 17); // u2: W=17
    const rnaQueryRow = Array.from(bMixedA.msa.subarray(protA.length, bMixedA.tokens));
    for (let r = 0; r < 4; r += 1) {
      assert.deepEqual(
        Array.from(bMixedA.msa.subarray(r * bMixedA.tokens + protA.length, (r + 1) * bMixedA.tokens)),
        rnaQueryRow,
        `row ${r} RNA columns must be backfilled with query`,
      );
    }

    // 7b) Mixed chain: Chain A RNA real MSA (3 rows) + Chain B protein no-MSA -> 4 rows, protein padded with GAP (21)
    const rnaA3m = `>q\n${rna}\n>r1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCC\n>r2\nUGCGUACUGCCGUGGAAACACGGCAGUACGCC\n`;
    const jobMixedB = mergeJobAlignments({ unpaired: [rnaA3m, null], paired: [null, null] }, [rna, protA], ["rna", "protein"]);
    const bMixedB = af3BatchFromA3m(`${rna}:${protA}`, jobMixedB.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna", "protein"], msaColumnKinds: jobMixedB.msaColumnKinds,
    }).batch;
    assert.equal(bMixedB.sequences, 4);
    assert.deepEqual(Array.from(bMixedB.msa.subarray(0, bMixedB.tokens)), Array.from(bMixedB.msa.subarray(bMixedB.tokens, 2 * bMixedB.tokens)));
    for (let r = 2; r < 4; r += 1) {
      for (let t = rna.length; t < bMixedB.tokens; t += 1) {
        assert.equal(bMixedB.msa[r * bMixedB.tokens + t], 21, `row ${r} protein token ${t} must be GAP (21)`);
      }
    }

    // 8) Ligand-only (C === 0) is a safe no-op without crash
    const bLigOnly = af3BatchFromA3m("", null, { ...featuriserDialect(NUCLEO1), ligands: [SMALL_LIGAND] }).batch;
    assert.equal(bLigOnly.sequences, 1);
    assert.deepEqual(Array.from(bLigOnly.msa), [20, 20, 20]);
    assert.equal(applyNucleoMsa(bLigOnly, []), false);

    // 9) Non-Nucleo dialects stay completely unchanged (PROTENIX2 -> 2 rows per 357f7a0; OPENDDE/BOLTZ2 -> 1 row; ALPHAFOLD3 -> 2 rows)
    const pxNoMsa = af3BatchFromA3m(rna, null, { ...featuriserDialect(PROTENIX2), chainKinds: ["rna"] }).batch;
    const pxQueryOnly = af3BatchFromA3m(rna, rnaQueryOnly, {
      ...featuriserDialect(PROTENIX2), chainKinds: ["rna"], msaColumnKinds: Array(rna.length).fill("rna"),
    }).batch;
    const openddeNoMsa = af3BatchFromA3m(rna, null, { ...featuriserDialect(DIALECTS.opendde), chainKinds: ["rna"] }).batch;
    const af3NoMsa = af3BatchFromA3m(rna, null, { ...featuriserDialect(ALPHAFOLD3), chainKinds: ["rna"] }).batch;
    const boltzNoMsa = af3BatchFromA3m(rna, null, { ...featuriserDialect(DIALECTS.boltz2), chainKinds: ["rna"] }).batch;
    assert.equal(pxNoMsa.sequences, 2, "PROTENIX2 single-seq no-MSA keeps 2 query rows (357f7a0)");
    assert.equal(pxQueryOnly.sequences, 2, "PROTENIX2 query-only keeps 2 query rows (357f7a0)");
    assert.equal(openddeNoMsa.sequences, 1, "OPENDDE single-seq no-MSA must stay 1 row");
    assert.equal(boltzNoMsa.sequences, 1, "BOLTZ2 single-seq no-MSA must stay 1 row");
    assert.equal(af3NoMsa.sequences, 2, "ALPHAFOLD3 single-seq no-MSA preserves its native 2-row behavior");
  });

  it("aligns heteromer misfit paired MSA clearing and any-chain species-pairing detection with colabfold-cpp", () => {
    const protA = "MKKVLLVAGSTGIGKAAAKL";
    const protB = "ACDEFGHIKLMNPQRSTVWY";
    const unpA = `>q\n${protA}\n>u1\nAKKVLLVAGSTGIGKAAAKL\n`;
    const unpB = `>q\n${protB}\n>b1\nACDEFGHIKLMNPQRSTVWA\n`;

    // 1) Misfit paired block on a heteromer chain is cleared cleanly (no row-depth throw, no bogus species pairing)
    const misfitPairA = `>wrong\nAAAAAAAAAAAAAAAAAAAA\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n>sp|P12346|A_MOUSE\nWKKVLLVAGSTGIGKAAAKL\n`;
    const validPairB = `>q\n${protB}\n>p1\nACDEFGHIKLMNPQRSTVWF\n`;
    const bMisfitHet = featuriseProtein(`${protA}:${protB}`, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bMisfitHet, [
      { sequence: protA, kind: "protein", paired: misfitPairA, unpaired: unpA },
      { sequence: protB, kind: "protein", paired: validPairB, unpaired: unpB },
    ]), true);
    // Chain A's misfit paired block was dropped, so chain B's 2-row paired block gives pairedRows=2 and chain A is GAP on row 1.
    assert.equal(bMisfitHet.pairedRows, 2);
    assert.equal(bMisfitHet.msa[1 * bMisfitHet.tokens + 0], 21, "misfit chain A paired row must be GAP (21)");
    assert.equal(bMisfitHet.msa[1 * bMisfitHet.tokens + 39], 13, "valid chain B paired row keeps F (13)");

    // 2) Any-chain species-pairing trigger: Chain A has UniProt headers (2 rows), Chain B has generic headers (3 rows).
    // Matching C++ protenix_pool.h (any) & genuine Nucleo pair_chains_by_species, this enters species pairing and keeps
    // only query row 0 (no shared species) instead of throwing a row-aligned depth error.
    const spPairA = `>q\n${protA}\n>sp|P12345|A_HUMAN\nAKKVLLVAGSTGIGKAAAKL\n`;
    const genericPairB = `>q\n${protB}\n>gen1\nACDEFGHIKLMNPQRSTVWF\n>gen2\nACDEFGHIKLMNPQRSTVWG\n`;
    const bAnySpecies = featuriseProtein(`${protA}:${protB}`, featuriserDialect(NUCLEO1));
    assert.equal(applyNucleoMsa(bAnySpecies, [
      { sequence: protA, kind: "protein", paired: spPairA, unpaired: unpA },
      { sequence: protB, kind: "protein", paired: genericPairB, unpaired: unpB },
    ]), true);
    assert.equal(bAnySpecies.pairedRows, 1, "species pairing with no shared species keeps only query row 0");
    assert.equal(bAnySpecies.sequences, 2, "1 paired query row + 1 unpaired homolog row");
  });

  it("drops wrong-length misfit pairedMsa in af3BatchFromA3m for NUCLEO1 without mutating input or altering non-Nucleo models", () => {
    const protA = "MKKVLLVAGSTGIGKAAAKL";
    const protB = "ACDEFGHIKLMNPQRSTVWY";
    const rna = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC";
    const unpA = `>q\n${protA}\n>u1\nMKKVLLVAGSTGIGKAAAKM\n`;
    const unpRna = `>q\n${rna}\n>r1\nAGCGUACUGCCGUGGAAACACGGCAGUACGCU\n`;
    const validPairB = `>q\n${protB}\n>p1\nACDEFGHIKLMNPQRSTVWF\n`;
    const misfitShort = ">bad\nACDEF\n>h1\nACDEG\n";

    // 1a) Single-protein, unpaired absent, wrong-length pairedMsa -> 2 query rows
    const singleNoUnp = mergeJobAlignments({ unpaired: [null], paired: [misfitShort] }, [protA], ["protein"]);
    const resSingleNoUnp = af3BatchFromA3m(protA, singleNoUnp.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein"], msaColumnKinds: singleNoUnp.msaColumnKinds,
    });
    assert.equal(resSingleNoUnp.batch.sequences, 2);
    assert.equal(resSingleNoUnp.batch.pairedRows, 1);
    assert.ok(resSingleNoUnp.rows && Array.isArray(resSingleNoUnp.rows.msa));
    assert.equal(singleNoUnp.alignment.paired, misfitShort, "caller alignment.paired must not be mutated");
    assert.equal(singleNoUnp.alignment.perChain.paired[0], misfitShort, "caller perChain.paired must not be mutated");

    // 1b) Single-protein, with unpaired + wrong-length pairedMsa -> unpaired rows intact (3 rows, pairedRows=1)
    const singleWithUnp = mergeJobAlignments({ unpaired: [unpA], paired: [misfitShort] }, [protA], ["protein"]);
    const bSingleWithUnp = af3BatchFromA3m(protA, singleWithUnp.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein"], msaColumnKinds: singleWithUnp.msaColumnKinds,
    }).batch;
    assert.equal(bSingleWithUnp.sequences, 3);
    assert.equal(bSingleWithUnp.pairedRows, 1);
    assert.equal(bSingleWithUnp.msa[2 * protA.length + (protA.length - 1)], 12, "unpaired homolog M (12) stays intact");

    // 2) Protein + RNA with wrong-length pairedMsa on protein -> succeeds cleanly, preserves both unpaired blocks
    const protRna = mergeJobAlignments(
      { unpaired: [unpA, unpRna], paired: [misfitShort, null] },
      [protA, rna],
      ["protein", "rna"],
    );
    const protRnaPairedBefore = protRna.alignment.paired;
    const bProtRna = af3BatchFromA3m(`${protA}:${rna}`, protRna.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "rna"], msaColumnKinds: protRna.msaColumnKinds,
    }).batch;
    assert.equal(bProtRna.sequences, 3);
    assert.equal(bProtRna.pairedRows, 1);
    assert.equal(bProtRna.msa[2 * bProtRna.tokens + (protA.length - 1)], 12, "protein unpaired homolog M (12) kept");
    assert.equal(bProtRna.msa[2 * bProtRna.tokens + protA.length], 22, "RNA unpaired homolog A (22) kept");
    assert.equal(protRna.alignment.paired, protRnaPairedBefore, "protein+RNA alignment must not be mutated");

    // 3a) Multi-protein heteromer, no unpaired, wrong-length pairedMsa -> 1 query row
    const hetOnlyMisfit = mergeJobAlignments(
      { unpaired: [null, null], paired: [misfitShort, null] },
      [protA, protB],
      ["protein", "protein"],
    );
    const bHetOnlyMisfit = af3BatchFromA3m(`${protA}:${protB}`, hetOnlyMisfit.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"], msaColumnKinds: hetOnlyMisfit.msaColumnKinds,
    }).batch;
    assert.equal(bHetOnlyMisfit.sequences, 1);
    assert.equal(bHetOnlyMisfit.pairedRows, 1);

    // 3b) Multi-protein heteromer, 1 wrong-length misfit + 1 valid paired block -> valid paired block preserved
    const hetMixed = mergeJobAlignments(
      { unpaired: [unpA, null], paired: [misfitShort, validPairB] },
      [protA, protB],
      ["protein", "protein"],
    );
    const hetMixedPairedBefore = hetMixed.alignment.paired;
    const bHetMixed = af3BatchFromA3m(`${protA}:${protB}`, hetMixed.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"], msaColumnKinds: hetMixed.msaColumnKinds,
    }).batch;
    assert.equal(bHetMixed.pairedRows, 2, "valid chain B paired block must be preserved");
    assert.equal(bHetMixed.msa[1 * bHetMixed.tokens + 0], 21, "misfit chain A paired row is GAP (21)");
    assert.equal(bHetMixed.msa[1 * bHetMixed.tokens + 39], 13, "valid chain B paired row keeps F (13)");
    assert.equal(hetMixed.alignment.paired, hetMixedPairedBefore, "mixed heteromer alignment must not be mutated");
    assert.equal(hetMixed.alignment.perChain.paired[0], misfitShort, "mixed heteromer perChain.paired must not be mutated");

    // 3c) Species-tagged mixed heteromer (1 wrong-length misfit + 1 valid UniProt paired) & RNA wrong-length misfit
    const spPairB = `>q\n${protB}\n>sp|Q12345|B_HUMAN\nACDEFGHIKLMNPQRSTVWF\n`;
    const hetSpMixed = mergeJobAlignments(
      { unpaired: [unpA, null], paired: [misfitShort, spPairB] },
      [protA, protB],
      ["protein", "protein"],
    );
    const bHetSpMixed = af3BatchFromA3m(`${protA}:${protB}`, hetSpMixed.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"], msaColumnKinds: hetSpMixed.msaColumnKinds,
    }).batch;
    assert.equal(bHetSpMixed.pairedRows, 1, "single species-tagged chain with misfit partner keeps only query row 0");
    assert.equal(bHetSpMixed.sequences, 2, "1 paired query row + 1 chain A unpaired homolog row");

    const rnaMisfit = mergeJobAlignments(
      { unpaired: [unpA, unpRna], paired: [null, ">bad_rna\nGGCC\n"] },
      [protA, rna],
      ["protein", "rna"],
    );
    const bRnaMisfit = af3BatchFromA3m(`${protA}:${rna}`, rnaMisfit.alignment, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "rna"], msaColumnKinds: rnaMisfit.msaColumnKinds,
    }).batch;
    assert.equal(bRnaMisfit.sequences, 3);
    assert.equal(bRnaMisfit.pairedRows, 1);

    // 4) Standalone merged alignment.paired wrong-length block (no perChain) -> dropped cleanly without mutating input
    const standaloneSingle = { unpaired: unpA, paired: misfitShort };
    const bStandaloneSingle = af3BatchFromA3m(protA, standaloneSingle, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein"],
    }).batch;
    assert.equal(bStandaloneSingle.sequences, 3);
    assert.equal(bStandaloneSingle.pairedRows, 1);
    assert.equal(standaloneSingle.paired, misfitShort, "standalone single alignment must not be mutated");

    const standaloneHet = { unpaired: null, paired: misfitShort };
    const bStandaloneHet = af3BatchFromA3m(`${protA}:${protB}`, standaloneHet, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["protein", "protein"],
    }).batch;
    assert.equal(bStandaloneHet.sequences, 1);
    assert.equal(bStandaloneHet.pairedRows, 1);
    assert.equal(standaloneHet.paired, misfitShort, "standalone heteromer alignment must not be mutated");

    // 5) Non-Nucleo models (ALPHAFOLD3, PROTENIX2, BOLTZ2) still throw on wrong-length pairedMsa
    for (const [name, dialect] of [["ALPHAFOLD3", ALPHAFOLD3], ["PROTENIX2", PROTENIX2], ["BOLTZ2", DIALECTS.boltz2]]) {
      assert.throws(
        () => af3BatchFromA3m(protA, singleWithUnp.alignment, {
          ...featuriserDialect(dialect), chainKinds: ["protein"], msaColumnKinds: singleWithUnp.msaColumnKinds,
        }),
        /columns|wrong aligned length/,
        `${name} must still throw on wrong-length perChain pairedMsa`,
      );
      assert.throws(
        () => af3BatchFromA3m(protA, standaloneSingle, {
          ...featuriserDialect(dialect), chainKinds: ["protein"],
        }),
        /columns|wrong aligned length/,
        `${name} must still throw on wrong-length standalone pairedMsa`,
      );
    }
  });
});

describe("US-align RNA d0 and ptm_rna (parity with Nucleo tests/test_ptm_rna.py)", () => {
  it("matches upstream calculate_normalization_rna exact values", () => {
    assert.deepEqual(
      [5, 12, 16, 20, 24, 29].map(tmScoreRnaD0),
      [0.3, 0.4, 0.5, 0.6, 0.7, 0.7],
    );
    assert.ok(Math.abs(tmScoreRnaD0(100) - (0.6 * Math.sqrt(99.5) - 2.5)) < 1e-12);
  });

  it("matches sub-matrix RNA pTM on mixed RNA+protein logits and keeps chainTmInfo/interfaceTmTerm intact", () => {
    const n = 10;
    const k = 6; // first 6 tokens RNA, last 4 protein
    const bins = 64;
    const centres = Float64Array.from({ length: bins }, (_, b) => (32 / bins) * (b + 0.5));
    // Deterministic pseudo-random logits
    const logits = new Float32Array(n * n * bins);
    for (let idx = 0; idx < logits.length; idx += 1) {
      logits[idx] = Math.sin(idx * 0.13 + 0.7) * 2.0;
    }
    const asymId = Int32Array.from({ length: n }, (_, i) => (i < k ? 1 : 2));
    const seqMask = Float32Array.from({ length: n }, () => 1);
    const isRna = Float32Array.from({ length: n }, (_, i) => (i < k ? 1 : 0));
    const frame = Uint8Array.from({ length: n }, () => 1);

    const info = chainTmInfo(asymId, seqMask, centres);
    // interfaceTmTerm must remain valid on unmodified chainTmInfo layout
    const ifaceRef = interfaceTmTerm(logits, n, info);

    const terms = tmTermsFromLogits(
      logits, n,
      tmPerBinFor(centres, tmScoreD0(n)),
      info,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
    );
    assert.equal(terms.interface.length, ifaceRef.length);
    for (let i = 0; i < ifaceRef.length; i += 1) {
      assert.ok(Math.abs(terms.interface[i] - ifaceRef[i]) < 1e-6);
    }

    const mixed = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface, tmRna: terms.rna,
      isRna, tokens: n, asymId, seqMask, frame,
    });

    // Compare against scoring ONLY the k x k RNA sub-matrix directly with RNA d0(k)
    const subLogits = new Float32Array(k * k * bins);
    for (let i = 0; i < k; i += 1) {
      for (let j = 0; j < k; j += 1) {
        subLogits.set(
          logits.subarray((i * n + j) * bins, (i * n + j + 1) * bins),
          (i * k + j) * bins,
        );
      }
    }
    const subTerms = tmTermsFromLogits(
      subLogits, k,
      tmPerBinFor(centres, tmScoreRnaD0(k)),
      chainTmInfo(asymId.subarray(0, k), seqMask.subarray(0, k), centres),
    );
    const subScores = af3TmScores({
      tmAdjusted: subTerms.adjusted, tmInterface: subTerms.interface,
      tokens: k, asymId: asymId.subarray(0, k), seqMask: seqMask.subarray(0, k),
      frame: frame.subarray(0, k),
    });
    assert.ok(Number.isFinite(mixed.ptmRna));
    assert.ok(Math.abs(mixed.ptmRna - subScores.ptm) < 1e-12,
      `mixed ptmRna (${mixed.ptmRna}) must equal RNA sub-matrix ptm (${subScores.ptm})`);
    assert.notEqual(mixed.ptm, mixed.ptmRna, "protein-d0 global pTM and RNA-d0 ptmRna must diverge");

    // Protein-only omits ptmRna (undefined, deliberate divergence from upstream 0.0)
    const protOnly = af3TmScores({
      tmAdjusted: terms.adjusted, tmInterface: terms.interface,
      tokens: n, asymId, seqMask, frame,
    });
    assert.equal(protOnly.ptmRna, undefined);

    // confidenceJson writes ptm_rna only when present and finite
    const withRna = JSON.parse(confidenceJson("GGGGAA", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7, ptmRna: mixed.ptmRna }));
    const withoutRna = JSON.parse(confidenceJson("ACDEFG", { plddt: [80, 81, 82, 83, 84, 85], meanPlddt: 82.5, ptm: 0.7 }));
    assert.equal(withRna.ptm_rna, mixed.ptmRna);
    assert.equal("ptm_rna" in withoutRna, false);
  });
});

describe("conditioning bundle loader, backward compatibility, and refusal", () => {
  it("loads RnaTemplateEmbedder and ContactMapModule from full nucleo1 manifest and stays compatible with core-only bundles", async () => {
    const emptyStore = { manifest: { tensors: {} } };
    const fusedStore = { manifest: { tensors: { "diffuser/evoformer/template_embedding/a_proj/weights": { shape: [108, 64] } } } };
    const fullStore = {
      manifest: NUCLEO1_MANIFEST,
      shape: (name) => NUCLEO1_MANIFEST.tensors[name].shape,
    };

    // Older PR #1 core-only nucleo1 bundle (no conditioning tensors) returns null cleanly
    assert.equal(await templateWeights(emptyStore, NUCLEO1, { shapesOnly: true }), null);
    assert.equal(await contactMapWeights(emptyStore, NUCLEO1, { shapesOnly: true }), null);

    // Full PR #2 nucleo1 manifest loads both modules with exact shapes
    const rnaTpl = await templateWeights(fullStore, NUCLEO1, { shapesOnly: true });
    assert.equal(rnaTpl.rnaTemplate, true);
    assert.equal(rnaTpl.channels, 128);
    assert.equal(rnaTpl.targetFeatWidth, 447);
    assert.equal(rnaTpl.distanceBins, 39);
    assert.equal(rnaTpl.blocks.length, 2);

    const cm = await contactMapWeights(fullStore, NUCLEO1, { shapesOnly: true });
    assert.equal(cm.pairChannels, 128);
    assert.equal(cm.singleChannels, 384);
    assert.equal(cm.targetFeatWidth, 447);
    assert.equal(cm.contactFeatures, 5);
    assert.equal(cm.blocks.length, 4);

    // Dialect/bundle mismatches still fail loudly
    await assert.rejects(
      () => templateWeights(emptyStore, PROTENIX2, { shapesOnly: true }),
      /carries no template embedder/,
    );
    await assert.rejects(
      () => templateWeights(fusedStore, NUCLEO1, { shapesOnly: true }),
      /does not match/,
    );
    await assert.rejects(
      () => templateWeights(fullStore, PROTENIX2, { shapesOnly: true }),
      /rnaTemplateEmbedder/,
    );
    await assert.rejects(
      () => contactMapWeights(fullStore, PROTENIX2, { shapesOnly: true }),
      /contactMapModule/,
    );
  });

  it("refuses user-supplied templates or secondary structure in foldAf3, CPU runTrunk, and WebGL2 foldBatchWebGl2 when bundle lacks conditioning weights", async () => {
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        templates: [{ text: "ATOM ...", chain: 0 }],
        weights: { trunk: { dialect: NUCLEO1, template: null } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /has no template embedder/,
    );
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        secondaryStructure: "(((...)))",
        weights: { trunk: { dialect: NUCLEO1, template: null, contactMap: null } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /has no contact_map_module/,
    );
    // CPU runTrunk refuses conditioning on a core-only weight store (template: null / contactMap: null)
    const { batch: ssBatch } = af3BatchFromA3m("GGGAAACCC", null, {
      ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], secondaryStructure: "(((...)))",
    });
    const fakeSlot = { coords: new Float32Array(ssBatch.tokens * 3), mask: new Float32Array(ssBatch.tokens).fill(1) };
    assert.throws(
      () => runTrunk({ ...ssBatch, templateSlots: [fakeSlot] }, { template: null, contactMap: null }, NUCLEO1),
      /has no template embedder/,
    );
    assert.throws(
      () => runTrunk(ssBatch, { template: null, contactMap: null }, NUCLEO1),
      /has no contact_map_module/,
    );
    // WebGL2 foldBatchWebGl2 refuses conditioning on a core-only weight store before touching GL
    await assert.rejects(
      () => foldBatchWebGl2(ssBatch, { trunk: { dialect: NUCLEO1, template: null, contactMap: null } },
        { steps: 1, templateSlots: [fakeSlot] }),
      /has no template embedder/,
    );
    await assert.rejects(
      () => foldBatchWebGl2(ssBatch, { trunk: { dialect: NUCLEO1, template: null, contactMap: null } }, { steps: 1 }),
      /has no contact_map_module/,
    );
    // Nucleo refuses > MAX_RNA_TEMPLATE_SLOTS templates upfront in foldAf3
    await assert.rejects(
      () => foldAf3({
        sequence: "GGGAAACCC",
        chainKinds: ["rna"],
        templates: Array.from({ length: MAX_RNA_TEMPLATE_SLOTS + 1 }, () => ({ text: "ATOM ...", chain: 0 })),
        weights: { trunk: { dialect: NUCLEO1, template: { rnaTemplate: true }, contactMap: {} } },
        onStatus: () => {},
        onProgress: () => {},
      }),
      /at most 4 RNA template slots/,
    );
  });
});

describe("ContactMapModule dot-bracket parser and constraints (nucleo1)", () => {
  it("parses standard brackets, crossing pseudoknots (([)] [] {} <> Aa Bb), whitespace, and unambiguous : / & separators", () => {
    // Minimal crossing pseudoknot ([)]
    assert.deepEqual(parseDotBracket("([)]", [4]), [
      [{ chain: 0, index: 0 }, { chain: 0, index: 2 }],
      [{ chain: 0, index: 1 }, { chain: 0, index: 3 }],
    ]);

    const pk = parseDotBracket("((..[[..))..]]", [14]);
    assert.deepEqual(pk, [
      [{ chain: 0, index: 1 }, { chain: 0, index: 8 }],
      [{ chain: 0, index: 0 }, { chain: 0, index: 9 }],
      [{ chain: 0, index: 5 }, { chain: 0, index: 12 }],
      [{ chain: 0, index: 4 }, { chain: 0, index: 13 }],
    ]);

    // Whitespace / newlines stripped cleanly
    assert.deepEqual(parseDotBracket(" ((.. \n ..)) \t", [8]), parseDotBracket("((....))", [8]));

    const letters = parseDotBracket("AA.{.<.aa.}.>.", [14]);
    assert.equal(letters.length, 4);

    // Inter-chain duplex via ":" and "&"
    const duplexColon = parseDotBracket("((((:))))", [4, 4]);
    const duplexAmp = parseDotBracket("((((&))))", [4, 4]);
    assert.deepEqual(duplexColon, duplexAmp);
    assert.deepEqual(duplexColon, [
      [{ chain: 0, index: 3 }, { chain: 1, index: 0 }],
      [{ chain: 0, index: 2 }, { chain: 1, index: 1 }],
      [{ chain: 0, index: 1 }, { chain: 1, index: 2 }],
      [{ chain: 0, index: 0 }, { chain: 1, index: 3 }],
    ]);

    // Chain map form
    const mapPairs = parseDotBracket({ A: "((..))", B: "((..))" }, [6, 6]);
    assert.equal(mapPairs.length, 4);
  });

  it("rejects malformed dot-bracket strings and ambiguous ':' loudly", () => {
    assert.throws(() => parseDotBracket("((..)", [5]), /unclosed/);
    assert.throws(() => parseDotBracket("((..)))", [7]), /unbalanced/);
    assert.throws(() => parseDotBracket("((..])", [6]), /unbalanced/);
    assert.throws(() => parseDotBracket("((..))", [8]), /6 characters for 8 residues/);
    assert.throws(() => parseDotBracket("((?!))", [6]), /unknown character/);
    // ':' is unambiguously a chain separator only (never an unpaired symbol):
    // 1) Single-chain ':' is rejected as unknown character
    assert.throws(() => parseDotBracket("((..:..))", [9]), /unknown character ":"/);
    // 2) Off-by-one multi-chain ':' (length 21 === 10 + 11) must NOT shift chain 2 silently
    assert.throws(() => parseDotBracket("(((((....):(((((.....", [10, 11]), /chain 1: 10 characters for 11 residues/);
    // 3) Mixed ':' and '&' splits on both separators and rejects segment count mismatch
    assert.throws(() => parseDotBracket("((..:..))&....", [9, 4]), /3 chain segment\(s\) for 2 polymer chains/);
  });

  it("treats empty and whitespace-only secondaryStructure as absent on both Nucleo and non-Nucleo models", () => {
    for (const empty of ["", "   \n\t ", ["", "  "], { A: "  " }]) {
      const { batch: pxBatch } = af3BatchFromA3m("GGCC", null, {
        ...featuriserDialect(PROTENIX2), chainKinds: ["rna"], secondaryStructure: empty,
      });
      assert.equal(hasContactMap(pxBatch), false);
      const { batch: nucBatch } = af3BatchFromA3m("GGCC", null, {
        ...featuriserDialect(NUCLEO1), chainKinds: ["rna"], secondaryStructure: empty,
      });
      assert.equal(hasContactMap(nucBatch), false);
    }
  });

  it("validates contactMatrix finiteness, symmetry, diagonal, self-contact, and integer asym", () => {
    const baseOpts = { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] };
    const n = 4;
    // Upper-triangle contactMatrix is mirrored symmetrically
    const cmTri = new Float32Array(n * n);
    const maskTri = new Float32Array(n * n);
    cmTri[0 * n + 3] = -1.0;
    maskTri[0 * n + 3] = 1;
    const { batch: mirrored } = af3BatchFromA3m("GGCC", null, {
      ...baseOpts,
      constraints: [{ kind: "contactMatrix", contactMap: cmTri, contactMapMask: maskTri }],
    });
    assert.equal(mirrored.contactMap[0 * n + 3], -1.0);
    assert.equal(mirrored.contactMap[3 * n + 0], -1.0);
    assert.equal(mirrored.contactMapMask[3 * n + 0], 1);

    // NaN in contactMatrix value or mask throws
    const cmNan = new Float32Array(n * n);
    const maskOk = new Float32Array(n * n);
    cmNan[0 * n + 3] = Number.NaN;
    maskOk[0 * n + 3] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmNan, contactMapMask: maskOk }],
      }),
      /non-finite/,
    );
    const maskNan = new Float32Array(n * n);
    maskNan[1] = Number.NaN;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: new Float32Array(n * n), contactMapMask: maskNan }],
      }),
      /non-finite/,
    );
    assert.throws(() => packContactMapPairs(cmNan, maskOk, n), /non-finite/);

    // Conflicting asymmetric contactMatrix throws
    const cmAsym = new Float32Array(n * n);
    const maskAsym = new Float32Array(n * n);
    cmAsym[0 * n + 3] = 1.0;
    cmAsym[3 * n + 0] = -1.0;
    maskAsym[0 * n + 3] = 1;
    maskAsym[3 * n + 0] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmAsym, contactMapMask: maskAsym }],
      }),
      /asymmetric/,
    );

    // Diagonal contactMatrix entry throws
    const cmDiag = new Float32Array(n * n);
    const maskDiag = new Float32Array(n * n);
    cmDiag[0] = 1.0;
    maskDiag[0] = 1;
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts, constraints: [{ kind: "contactMatrix", contactMap: cmDiag, contactMapMask: maskDiag }],
      }),
      /diagonal/,
    );

    // Self-contact i === j throws
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 0, residue: 2 }, weight: 1.0 }],
      }),
      /self-contact/,
    );

    // Non-integer asym throws for both secondaryStructure and contact
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "secondaryStructure", asym: 0.5, dotBracket: "(..)" }],
      }),
      /must be an integer/,
    );
    assert.throws(
      () => af3BatchFromA3m("GGCC", null, {
        ...baseOpts,
        constraints: [{ kind: "contact", token1: { asym: 0.5, residue: 1 }, token2: { asym: 0, residue: 2 }, weight: 1.0 }],
      }),
      /non-negative integer/,
    );
  });

  it("applies secondaryStructure and signed contacts to nucleo1 batches and refuses non-Nucleo models", () => {
    const { batch } = af3BatchFromA3m("GGCGAAAACGCC", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      secondaryStructure: "((((....))))",
      constraints: [
        { kind: "contact", token1: { asym: 0, residue: 1 }, token2: { asym: 0, residue: 6 }, weight: -1.0 },
        { kind: "contact", token1: { asym: 0, residue: 2 }, token2: { asym: 0, residue: 7 }, weight: 0.0 },
      ],
    });
    assert.equal(hasContactMap(batch), true);
    const n = batch.tokens;
    // Canonical base pairs symmetric +1.0
    assert.equal(batch.contactMap[0 * n + 11], 1.0);
    assert.equal(batch.contactMap[11 * n + 0], 1.0);
    assert.equal(batch.contactMapMask[0 * n + 11], 1);
    // Negative far-apart pair
    assert.equal(batch.contactMap[0 * n + 5], -1.0);
    assert.equal(batch.contactMapMask[0 * n + 5], 1);
    // Known in-between (0.0 with mask=1)
    assert.equal(batch.contactMap[1 * n + 6], 0.0);
    assert.equal(batch.contactMapMask[1 * n + 6], 1);
    // Unknown pair stays 0/0
    assert.equal(batch.contactMapMask[0 * n + 1], 0);

    const packed = packContactMapPairs(batch.contactMap, batch.contactMapMask, n);
    assert.equal(packed.length, n * n * 2);
    assert.equal(packed[(0 * n + 5) * 2], -1.0);
    assert.equal(packed[(0 * n + 5) * 2 + 1], 1.0);

    // Non-Nucleo model refuses secondaryStructure
    assert.throws(
      () => af3BatchFromA3m("GGCGAAAACGCC", null, {
        ...featuriserDialect(PROTENIX2),
        chainKinds: ["rna"],
        secondaryStructure: "((((....))))",
      }),
      /not trained/,
    );
    // Unpaired-only dot-bracket leaves contactMap inactive (exact no-op)
    const { batch: unpaired } = af3BatchFromA3m("GGGG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
      secondaryStructure: "....",
    });
    assert.equal(hasContactMap(unpaired), false);
    assert.equal(contactMapModule(unpaired, null, NUCLEO1), null);
  });
});

describe("RnaTemplateEmbedder C1' featurisation and strict binning (nucleo1)", () => {
  const MINI_PDB = [
    "ATOM      1  C1'   G A   1       0.000   0.000   0.000  1.00 90.00           C",
    "ATOM      2  C1'   C A   2       3.250   0.000   0.000  1.00 90.00           C",
    "ATOM      3  C1'   A A   3       4.500   0.000   0.000  1.00 90.00           C",
    "ATOM      4  C1'   U A   4       5.000   0.000   0.000  1.00 90.00           C",
    "ATOM      5  C1'   G A   5      52.000   0.000   0.000  1.00 90.00           C",
  ].join("\n");

  const MINI_CIF = [
    "data_mini",
    "loop_",
    "_atom_site.group_PDB",
    "_atom_site.auth_atom_id",
    "_atom_site.auth_comp_id",
    "_atom_site.auth_asym_id",
    "_atom_site.auth_seq_id",
    "_atom_site.Cartn_x",
    "_atom_site.Cartn_y",
    "_atom_site.Cartn_z",
    "_atom_site.occupancy",
    "ATOM \"C1'\" G A 1 0.0 0.0 0.0 1.0",
    "ATOM \"C1'\" C A 2 3.25 0.0 0.0 1.0",
    "ATOM \"C1'\" A A 3 4.5 0.0 0.0 1.0",
    "ATOM \"C1'\" U A 4 5.0 0.0 0.0 1.0",
    "ATOM \"C1'\" G A 5 52.0 0.0 0.0 1.0",
  ].join("\n");

  it("extracts identical C1' slots from PDB and mmCIF, supports partial ranges, and enforces strict open-interval bins", () => {
    const { batch } = af3BatchFromA3m("GCAUG", null, { ...featuriserDialect(NUCLEO1), chainKinds: ["rna"] });
    const slotPdb = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A" });
    const slotCif = rnaTemplateSlotFromStructure(MINI_CIF, batch, { chain: "A" });
    assert.equal(slotPdb.covered, 5);
    assert.deepEqual(Array.from(slotPdb.coords), Array.from(slotCif.coords));
    assert.deepEqual(Array.from(slotPdb.mask), [1, 1, 1, 1, 1]);

    // Partial/masked slot via ranges
    const partial = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", ranges: [[1, 3]] });
    assert.equal(partial.covered, 3);
    assert.deepEqual(Array.from(partial.mask), [1, 1, 1, 0, 0]);

    // Strict open-interval binning: (lower, upper) with lower=3.25+1.25*b, upper=4.50+1.25*b
    const packed = packRnaTemplateSlot(slotPdb, 5);
    const pairBin = (i, j) => packed[(i * 5 + j) * 2];
    const pairDist = (i, j) => packed[(i * 5 + j) * 2 + 1];
    // Diagonal 0.0 -> bin 0 (no bin)
    assert.equal(pairBin(0, 0), 0);
    assert.equal(pairDist(0, 0), 0);
    // Exact lower edge 3.25 -> bin 0 (strict >)
    assert.equal(pairBin(0, 1), 0);
    assert.ok(Math.abs(pairDist(0, 1) - 3.25) < 1e-6);
    // Exact boundary 4.50 -> bin 0 (neither < 4.50 nor > 4.50!)
    assert.equal(pairBin(0, 2), 0);
    // Interior 5.00 lies in bin 1: (4.50, 5.75) -> binPlusOne = 2
    assert.equal(pairBin(0, 3), 2);
    // Exact upper end 52.00 -> bin 0 (strict < 52.0)
    assert.equal(pairBin(0, 4), 0);
    // Interior 52.0 - 5.0 = 47.0 -> bin floor((47 - 3.25)/1.25) = 35: (47.0 is exact lower edge 3.25+1.25*35=47.0 -> 0!)
    assert.equal(pairBin(3, 4), 0);
    // 52.0 - 3.25 = 48.75 -> (48.25? 3.25+1.25*36=48.25, upper=49.50 -> bin 36 -> binPlusOne = 37)
    assert.equal(pairBin(1, 4), 37);
    assert.equal(RNA_TEMPLATE_BINS, 39);

    // Empty slots -> exact no-op; empty all-masked slots dropped by normalizeRnaTemplateSlots
    assert.equal(rnaTemplateEmbedding({ tokens: 5, slots: [] }, null, NUCLEO1), null);
    const emptySlot = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "Z", allowEmpty: true });
    assert.equal(emptySlot.covered, 0);
    assert.deepEqual(normalizeRnaTemplateSlots([emptySlot], 5), []);
    assert.equal(normalizeRnaTemplateSlots([slotPdb, emptySlot], 5).length, 1);

    // Flat plain-object residueMap works identically to Map; unmatched non-empty residueMap throws
    const flatObj = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { 1: 5, 2: 4 } });
    const flatMap = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: new Map([[1, 5], [2, 4]]) });
    assert.equal(flatObj.covered, 2);
    assert.deepEqual(Array.from(flatObj.coords), Array.from(flatMap.coords));
    assert.deepEqual(Array.from(flatObj.mask), [1, 1, 0, 0, 0]);
    assert.equal(flatObj.coords[0], 52.0);
    assert.equal(flatObj.coords[3], 5.0);
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { 99: 100 } }),
      /residueMap matched 0 tokens/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "A", residueMap: { Z: { 1: 1 } } }),
      /residueMap matched 0 tokens/,
    );

    // Legacy C1* atom name accepted in both PDB and mmCIF
    const legacyPdb = MINI_PDB.replaceAll("C1'", "C1*");
    const legacyCif = MINI_CIF.replaceAll("C1'", "C1*");
    const slotLegacyPdb = rnaTemplateSlotFromStructure(legacyPdb, batch, { chain: "A" });
    const slotLegacyCif = rnaTemplateSlotFromStructure(legacyCif, batch, { chain: "A" });
    assert.equal(slotLegacyPdb.covered, 5);
    assert.deepEqual(Array.from(slotLegacyPdb.coords), Array.from(slotPdb.coords));
    assert.deepEqual(Array.from(slotLegacyCif.coords), Array.from(slotPdb.coords));

    // Refuses 0-mapped template, malformed slot shapes, non-finite coords/mask, and > MAX_RNA_TEMPLATE_SLOTS
    assert.throws(() => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chain: "Z" }), /mapped 0 tokens/);
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: new Float32Array(3), mask: new Float32Array(5) }], 5), /coords length/);
    const nanCoords = Float32Array.from(slotPdb.coords);
    nanCoords[0] = Number.NaN;
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: nanCoords, mask: slotPdb.mask }], 5), /non-finite/);
    const nanMask = Float32Array.from(slotPdb.mask);
    nanMask[2] = Number.NaN;
    assert.throws(() => normalizeRnaTemplateSlots([{ coords: slotPdb.coords, mask: nanMask }], 5), /non-finite/);
    assert.throws(
      () => normalizeRnaTemplateSlots(Array.from({ length: MAX_RNA_TEMPLATE_SLOTS + 1 }, () => slotPdb), 5),
      /at most 4 RNA template slots/,
    );
  });

  it("maps RNA-only templates onto RNP queries without conditioning protein chains (NB-17)", () => {
    const { batch } = af3BatchFromA3m("ACDEF:GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["protein", "rna"],
    });
    for (const text of [MINI_PDB, MINI_CIF]) {
      const slot = rnaTemplateSlotFromStructure(text, batch);
      assert.equal(slot.covered, 5);
      // Protein chain A (tokens 0..4) must stay completely unconditioned (mask === 0, coords === 0).
      assert.deepEqual(Array.from(slot.mask.subarray(0, 5)), [0, 0, 0, 0, 0]);
      assert.deepEqual(Array.from(slot.coords.subarray(0, 15)), Array(15).fill(0));
      // RNA chain B (tokens 5..9) must map 100% to template chain A.
      assert.deepEqual(Array.from(slot.mask.subarray(5, 10)), [1, 1, 1, 1, 1]);
      assert.equal(slot.coords[5 * 3], 0.0);
      assert.equal(slot.coords[6 * 3], 3.25);
      assert.equal(slot.coords[9 * 3], 52.0);
    }
  });

  it("maps RNA query onto RNP template PDB/mmCIF skipping protein chains and HETATM ATP C1' (NB-17 + NB-18)", () => {
    const rnpPdb = [
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C",
      "ATOM      2  CA  GLY A   2       4.000   5.000   6.000  1.00 90.00           C",
      "HETATM    3  C1' ATP A   1      99.000  99.000  99.000  1.00 90.00           C",
      "ATOM      4  C1'   G B   1       0.000   0.000   0.000  1.00 90.00           C",
      "ATOM      5  C1'   C B   2       3.250   0.000   0.000  1.00 90.00           C",
      "ATOM      6  C1'   A B   3       4.500   0.000   0.000  1.00 90.00           C",
      "ATOM      7  C1'   U B   4       5.000   0.000   0.000  1.00 90.00           C",
      "ATOM      8  C1'   G B   5      52.000   0.000   0.000  1.00 90.00           C",
    ].join("\n");
    const rnpCif = [
      "data_rnp",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "ATOM CA ALA A 1 1.0 2.0 3.0 1.0",
      "HETATM \"C1'\" ATP A 1 99.0 99.0 99.0 1.0",
      "ATOM \"C1'\" G B 1 0.0 0.0 0.0 1.0",
      "ATOM \"C1'\" C B 2 3.25 0.0 0.0 1.0",
      "ATOM \"C1'\" A B 3 4.5 0.0 0.0 1.0",
      "ATOM \"C1'\" U B 4 5.0 0.0 0.0 1.0",
      "ATOM \"C1'\" G B 5 52.0 0.0 0.0 1.0",
    ].join("\n");
    const { batch } = af3BatchFromA3m("GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
    });
    for (const text of [rnpPdb, rnpCif]) {
      const slot = rnaTemplateSlotFromStructure(text, batch);
      assert.equal(slot.covered, 5);
      assert.deepEqual(Array.from(slot.mask), [1, 1, 1, 1, 1]);
      assert.equal(slot.coords[0], 0.0);
      assert.equal(slot.coords[3], 3.25);
      assert.equal(slot.coords[12], 52.0);
    }
  });

  it("rejects templates containing only protein + HETATM ATP C1' + DNA C1' (NB-18)", () => {
    const nonRnaPdb = [
      "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C",
      "ATOM      2  CA  MSE A   2       2.000   2.000   3.000  1.00 90.00           C",
      "HETATM    3  C1' ATP A   1       0.000   0.000   0.000  1.00 90.00           C",
      "HETATM    4  C1' GTP A   2       3.500   0.000   0.000  1.00 90.00           C",
      "HETATM    5  C1' NAD A   3       7.000   0.000   0.000  1.00 90.00           C",
      "ATOM      6  C1'  DA B   1       0.000   1.000   0.000  1.00 90.00           C",
      "ATOM      7  C1'  DC B   2       3.500   1.000   0.000  1.00 90.00           C",
      "ATOM      8  C1'  DG B   3       7.000   1.000   0.000  1.00 90.00           C",
      "ATOM      9  C1'  DT B   4      10.500   1.000   0.000  1.00 90.00           C",
      "ATOM     10  C1'  DN B   5      14.000   1.000   0.000  1.00 90.00           C",
    ].join("\n");
    const nonRnaCif = [
      "data_nonrna",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "ATOM CA ALA A 1 1.0 2.0 3.0 1.0",
      "HETATM \"C1'\" ATP A 1 0.0 0.0 0.0 1.0",
      "HETATM \"C1'\" FAD A 2 3.5 0.0 0.0 1.0",
      "ATOM \"C1'\" DA B 1 0.0 1.0 0.0 1.0",
      "ATOM \"C1'\" DC B 2 3.5 1.0 0.0 1.0",
      "ATOM \"C1'\" DG B 3 7.0 1.0 0.0 1.0",
      "ATOM \"C1'\" DT B 4 10.5 1.0 0.0 1.0",
    ].join("\n");
    const { batch } = af3BatchFromA3m("GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
    });
    assert.throws(
      () => rnaTemplateSlotFromStructure(nonRnaPdb, batch),
      /no RNA chains with C1' atoms found in template/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(nonRnaCif, batch),
      /no RNA chains with C1' atoms found in template/,
    );
  });

  it("reads only Model 1 from multi-model NMR PDB and mmCIF templates while preserving default coordinateAtoms (NB-19)", () => {
    const nmrPdb = [
      "MODEL        1",
      "ATOM      1  C1'   G A   1       1.000   2.000   3.000  1.00 90.00           C",
      "ATOM      2  C1'   C A   2       6.000   2.000   3.000  1.00 90.00           C",
      "ATOM      3  C1'   A A   3      11.000   2.000   3.000  1.00 90.00           C",
      "ENDMDL",
      "MODEL        2",
      "ATOM      1  C1'   G A   1      91.000  92.000  93.000  1.00 90.00           C",
      "ATOM      2  C1'   C A   2      96.000  92.000  93.000  1.00 90.00           C",
      "ATOM      3  C1'   A A   3      99.000  92.000  93.000  1.00 90.00           C",
      "ATOM      4  C1'   U A   4      88.000  88.000  88.000  1.00 90.00           C",
      "ENDMDL",
    ].join("\n");
    const nmrCif = [
      "data_nmr",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM \"C1'\" G A 1 1.0 2.0 3.0 1.0 1",
      "ATOM \"C1'\" C A 2 6.0 2.0 3.0 1.0 1",
      "ATOM \"C1'\" G A 1 91.0 92.0 93.0 1.0 2",
      "ATOM \"C1'\" A A 3 11.0 2.0 3.0 1.0 1",
      "ATOM \"C1'\" U A 4 88.0 88.0 88.0 1.0 2",
    ].join("\n");

    // Default coordinateAtoms (firstModelOnly=false) remains untouched and parses all 7 lines;
    // opt-in firstModelOnly=true keeps strictly Model 1 (3 lines).
    assert.equal(coordinateAtoms(nmrPdb).points.length, 7);
    assert.equal(coordinateAtoms(nmrPdb, { firstModelOnly: true }).points.length, 3);

    const { batch } = af3BatchFromA3m("GCAU", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
    });
    for (const text of [nmrPdb, nmrCif]) {
      const slot = rnaTemplateSlotFromStructure(text, batch);
      assert.equal(slot.covered, 3, "Model 2 extra residue U4 must not be included");
      assert.deepEqual(Array.from(slot.mask), [1, 1, 1, 0]);
      assert.deepEqual(Array.from(slot.coords.subarray(0, 9)), [1, 2, 3, 6, 2, 3, 11, 2, 3]);
      assert.deepEqual(Array.from(slot.coords.subarray(9, 12)), [0, 0, 0]);
    }
  });

  it("refuses explicit chainMap or queryChain targeting protein, DNA, or ligand chains (NB-17)", () => {
    const { batch } = af3BatchFromA3m("ACDEF:ATCG:GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["protein", "dna", "rna"],
      ligands: [MG_ION],
    });
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chainMap: { A: "A" } }),
      /protein chain 0/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chainMap: { 0: "A", 2: "A" } }),
      /protein chain 0/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chainMap: { B: "A" } }),
      /dna chain 1/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { chainMap: { 3: "A" } }),
      /non-polymer\/ligand chain 3/,
    );
    assert.throws(
      () => rnaTemplateSlotFromStructure(MINI_PDB, batch, { queryChain: 0, chain: "A" }),
      /protein chain 0/,
    );
    // Explicit chainMap targeting the RNA chain C (asym 2) succeeds cleanly
    const ok = rnaTemplateSlotFromStructure(MINI_PDB, batch, { chainMap: { C: "A" } });
    assert.equal(ok.covered, 5);
    assert.deepEqual(Array.from(ok.mask.subarray(0, 9)), Array(9).fill(0));
    assert.deepEqual(Array.from(ok.mask.subarray(9, 14)), [1, 1, 1, 1, 1]);
    assert.equal(ok.mask[14], 0);
  });

  it("conditions only matching chain IDs on multi-RNA queries without spurious positional fallback (NB-17)", () => {
    const onlyChainCPdb = MINI_PDB.replaceAll(" A   ", " C   ");
    const { batch } = af3BatchFromA3m("GCAUG:GCAUG:GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "rna", "rna"],
    });
    const slot = rnaTemplateSlotFromStructure(onlyChainCPdb, batch);
    assert.equal(slot.covered, 5);
    // RNA A (0..4) and RNA B (5..9) must stay unconditioned; ONLY RNA C (10..14) is conditioned.
    assert.deepEqual(Array.from(slot.mask.subarray(0, 10)), Array(10).fill(0));
    assert.deepEqual(Array.from(slot.mask.subarray(10, 15)), [1, 1, 1, 1, 1]);
    assert.equal(slot.coords[10 * 3], 0.0);
    assert.equal(slot.coords[11 * 3], 3.25);
    assert.equal(slot.coords[14 * 3], 52.0);

    // Custom batch.outputChainIds matching works the same way
    const batchCustom = { ...batch, outputChainIds: ["R1", "R2", "C"] };
    const slotCustom = rnaTemplateSlotFromStructure(onlyChainCPdb, batchCustom);
    assert.deepEqual(Array.from(slotCustom.mask.subarray(0, 10)), Array(10).fill(0));
    assert.deepEqual(Array.from(slotCustom.mask.subarray(10, 15)), [1, 1, 1, 1, 1]);

    // When 0 RNA chain IDs match, positional fallback maps RNA chains strictly in order
    const onlyChainXPdb = MINI_PDB.replaceAll(" A   ", " X   ");
    const slotFallback = rnaTemplateSlotFromStructure(onlyChainXPdb, batch);
    assert.equal(slotFallback.covered, 5);
    assert.deepEqual(Array.from(slotFallback.mask.subarray(0, 5)), [1, 1, 1, 1, 1]);
    assert.deepEqual(Array.from(slotFallback.mask.subarray(5, 15)), Array(10).fill(0));
  });

  it("preserves unquoted C1' in mmCIF and resolves permuted job chainIds identically to colabfold-cpp", () => {
    const unquotedNmrCif = [
      "data_unquoted_nmr",
      "loop_",
      "_atom_site.group_PDB",
      "_atom_site.auth_atom_id",
      "_atom_site.auth_comp_id",
      "_atom_site.auth_asym_id",
      "_atom_site.auth_seq_id",
      "_atom_site.Cartn_x",
      "_atom_site.Cartn_y",
      "_atom_site.Cartn_z",
      "_atom_site.occupancy",
      "_atom_site.pdbx_PDB_model_num",
      "ATOM C1' G A 1 1.0 2.0 3.0 1.0 1",
      "ATOM C1' C A 2 6.0 2.0 3.0 1.0 1",
      "ATOM C1' A A 3 11.0 2.0 3.0 1.0 1",
      "ATOM C1' G A 1 91.0 92.0 93.0 1.0 2",
      "ATOM C1' U A 4 88.0 88.0 88.0 1.0 2",
    ].join("\n");
    const { batch: bUnq } = af3BatchFromA3m("GCAU", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna"],
    });
    const slotUnq = rnaTemplateSlotFromStructure(unquotedNmrCif, bUnq);
    assert.equal(slotUnq.covered, 3);
    assert.deepEqual(Array.from(slotUnq.mask), [1, 1, 1, 0]);
    assert.deepEqual(Array.from(slotUnq.coords.subarray(0, 9)), [1, 2, 3, 6, 2, 3, 11, 2, 3]);

    // Permuted job chainIds ["B", "A"] (chain 0 is "B", chain 1 is "A"):
    const { batch: bPerm } = af3BatchFromA3m("GCAUG:GCAUG", null, {
      ...featuriserDialect(NUCLEO1),
      chainKinds: ["rna", "rna"],
      chainIds: ["B", "A"],
      secondaryStructure: { A: "(...)", B: "....." },
    });
    // Chain "A" is asym 1 (tokens 5..9), so pair (5, 9) must be set and chain "B" (0..4) untouched
    assert.equal(bPerm.contactMap[5 * 10 + 9], 1.0);
    assert.equal(bPerm.contactMapMask[5 * 10 + 9], 1);
    assert.equal(bPerm.contactMapMask[0 * 10 + 4], 0);

    // chainMap { A: "A" } must resolve "A" to asym 1 (tokens 5..9), NOT positional asym 0
    const slotMapA = rnaTemplateSlotFromStructure(MINI_PDB, bPerm, {
      chainIds: ["B", "A"],
      chainMap: { A: "A" },
    });
    assert.deepEqual(Array.from(slotMapA.mask), [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]);

    // ranges { A: [[1, 2]] } with chainIds ["B", "A"] must constrain ONLY asym 1 ("A") and NOT leak onto asym 0 ("B")
    const twoChainPdb = `${MINI_PDB}\n${MINI_PDB.replaceAll(" A   ", " B   ")}`;
    const slotRanges = rnaTemplateSlotFromStructure(twoChainPdb, bPerm, {
      chainIds: ["B", "A"],
      ranges: { A: [[1, 2]] },
    });
    assert.deepEqual(Array.from(slotRanges.mask), [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]);

    // residueOffset { A: 1 } with chainIds ["B", "A"] must offset ONLY asym 1 ("A")
    const slotOff = rnaTemplateSlotFromStructure(twoChainPdb, bPerm, {
      chainIds: ["B", "A"],
      residueOffset: { A: 1 },
    });
    assert.deepEqual(Array.from(slotOff.mask), [1, 1, 1, 1, 1, 0, 1, 1, 1, 1]);
  });
});
