/**
 * Nucleo's RNA C1' 3D template featuriser (`nucleo/data/conditioning/template_cif.py` and
 * `nucleo/model/modules/rna_template.py` Supplementary Algorithm 3).
 *
 * Each template slot holds per-token coordinates (`coords`: Float32Array[tokens * 3]) and validity
 * (`mask`: Float32Array[tokens]). RNA polymer tokens take their residue's `ATOM` `C1'` (or legacy `C1*`)
 * coordinate from the first model of the template structure; non-RNA chains stay unconditioned.
 *
 * Distance binning uses Nucleo's exact strict open intervals (`nucleo/model/utils.py:194`):
 *   lower[b] = 3.25 + 1.25 * b,  upper[b] = 4.50 + 1.25 * b  (b = 0..38, 39 bins)
 *   dgram[b] = (dist > lower[b]) && (dist < upper[b])
 * Distances <= 3.25 A (including diagonal 0.0) and >= 52.0 A produce an all-zero one-hot vector.
 */
import { coordinateAtoms } from "../../heads/superpose-pdb.js";
import { parseCIFAtoms } from "../../input/mmcif-atoms.js";
import { chosenAltLocs } from "./template-input.js";

export const RNA_TEMPLATE_BIN_START = 3.25;
export const RNA_TEMPLATE_BIN_END = 52.0;
export const RNA_TEMPLATE_BIN_STEP = 1.25;
export const RNA_TEMPLATE_BINS = 39;
/** Upstream `nucleo/data/conditioning/slots.py:MAX_TEMPLATE_SLOTS` (`data.template.max_template_features`). */
export const MAX_RNA_TEMPLATE_SLOTS = 4;

/**
 * Residue names explicitly excluded from RNA template C1' extraction:
 * the 20 standard amino acids + UNK/MSE/SEC/PYL, plus standard DNA residues.
 * `HETATM` records (ATP/GTP/NAD/FAD/etc. carrying a C1' atom) are rejected separately via ATOM-only filtering.
 */
const NON_RNA_RESIDUES = new Set([
  "ALA", "ARG", "ASN", "ASP", "CYS",
  "GLN", "GLU", "GLY", "HIS", "ILE",
  "LEU", "LYS", "MET", "PHE", "PRO",
  "SER", "THR", "TRP", "TYR", "VAL",
  "UNK", "MSE", "SEC", "PYL",
  "DA", "DC", "DG", "DT", "DN", "DI", "DU",
]);

function isRnaTemplateResidue(resName) {
  const upper = (resName ?? "").trim().toUpperCase();
  return upper.length > 0 && upper !== "." && upper !== "?" && !NON_RNA_RESIDUES.has(upper);
}

function parseStructurePositions(text) {
  const c1Positions = new Map();
  const c1Exact = new Set();
  const rnaTemplateChains = [];
  const seenRnaChains = new Set();
  const noteRnaChain = (chain) => {
    if (!seenRnaChains.has(chain)) { seenRnaChains.add(chain); rnaTemplateChains.push(chain); }
  };
  const recordRnaC1 = (chain, resSeq, name, pos) => {
    if (name !== "C1'" && name !== "C1*") return;
    const baseKey = `${chain}:${resSeq}`;
    if (name === "C1'") {
      if (!c1Exact.has(baseKey)) {
        c1Exact.add(baseKey);
        c1Positions.set(baseKey, pos);
        noteRnaChain(chain);
      }
    } else if (!c1Positions.has(baseKey)) {
      c1Positions.set(baseKey, pos);
      noteRnaChain(chain);
    }
  };

  if (text.includes("_atom_site.")) {
    const raw = parseCIFAtoms(text);
    const rnaAtoms = [];
    const altInput = [];
    for (const a of raw) {
      if (a.hetero) continue;
      if (!isRnaTemplateResidue(a.resName)) continue;
      if (!Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(a.z)) continue;
      if (!Number.isFinite(a.resSeq)) continue;
      rnaAtoms.push(a);
      altInput.push({
        key: `${a.chain}:${a.resSeq}${a.iCode}`,
        altLoc: a.altLoc,
        occupancy: a.occupancy,
      });
    }
    const keep = chosenAltLocs(altInput);
    for (const a of rnaAtoms) {
      const resKey = `${a.chain}:${a.resSeq}${a.iCode}`;
      if (a.altLoc !== "" && keep.get(resKey) !== a.altLoc) continue;
      recordRnaC1(a.chain, a.resSeq, a.name, [a.x, a.y, a.z]);
    }
  } else {
    const atoms = coordinateAtoms(text, { firstModelOnly: true });
    const rnaIndices = [];
    const altInput = [];
    for (let i = 0; i < atoms.points.length; i += 1) {
      if (atoms.hetero[i]) continue;
      if (!isRnaTemplateResidue(atoms.residueNames[i])) continue;
      rnaIndices.push(i);
      altInput.push({
        key: `${atoms.chains[i]}:${atoms.residues[i]}`,
        altLoc: atoms.altLocs[i],
        occupancy: atoms.occupancies[i],
      });
    }
    const keep = chosenAltLocs(altInput);
    for (const i of rnaIndices) {
      const chain = atoms.chains[i];
      const resKey = `${chain}:${atoms.residues[i]}`;
      if (atoms.altLocs[i] !== "" && keep.get(resKey) !== atoms.altLocs[i]) continue;
      const resSeq = parseInt(atoms.residues[i], 10);
      if (!Number.isFinite(resSeq)) continue;
      recordRnaC1(chain, resSeq, atoms.names[i], atoms.points[i]);
    }
  }
  return { c1Positions, rnaTemplateChains };
}

function queryChainId(batch, asym, optionsChainIds = undefined) {
  const id = batch?.outputChainIds?.[asym] || batch?.chainIds?.[asym] || optionsChainIds?.[asym];
  if (typeof id === "string" && id.length > 0) return id;
  return asym < 26 ? String.fromCharCode(65 + asym) : undefined;
}

function resolveChainKey(key, batch = undefined, optionsChainIds = undefined) {
  if (typeof key === "number") return key;
  if (/^\d+$/.test(key)) return Number(key);
  if (/^chain_\d+$/.test(key)) return Number(key.slice(6));
  const ids = batch?.outputChainIds ?? batch?.chainIds ?? optionsChainIds;
  if (Array.isArray(ids) && key.length > 0) {
    const idx = ids.indexOf(key);
    if (idx >= 0) return idx;
  }
  if (key.length === 1 && key >= "A" && key <= "Z") return key.charCodeAt(0) - 65;
  throw new Error(`rnaTemplateSlotFromStructure: invalid chain key ${JSON.stringify(key)}`);
}

function assertRnaQueryAsym(batch, nPolymer, asym, label) {
  if (!Number.isInteger(asym) || asym < 0) {
    throw new Error(`rnaTemplateSlotFromStructure: ${label} chain ${asym} must be a non-negative integer`);
  }
  if (asym >= nPolymer) {
    throw new Error(
      `rnaTemplateSlotFromStructure: ${label} targets non-polymer/ligand chain ${asym}; RNA templates can only condition RNA chains`,
    );
  }
  const kind = batch.chainKinds?.[asym] ?? "protein";
  if (kind !== "rna") {
    throw new Error(
      `rnaTemplateSlotFromStructure: ${label} targets ${kind} chain ${asym}; RNA templates can only condition RNA chains`,
    );
  }
}

function lookupChainEntry(spec, asym, batch, optionsChainIds) {
  if (spec[asym] !== undefined) return spec[asym];
  const id = queryChainId(batch, asym, optionsChainIds);
  if (id !== undefined && spec[id] !== undefined) return spec[id];
  const letter = asym < 26 ? String.fromCharCode(65 + asym) : undefined;
  if (letter !== undefined) {
    const ids = batch?.outputChainIds ?? batch?.chainIds ?? optionsChainIds;
    const belongsToOther = Array.isArray(ids) && ids.some((cid, i) => i !== asym && cid === letter);
    if (!belongsToOther && spec[letter] !== undefined) return spec[letter];
  }
  if (spec[`chain_${asym}`] !== undefined) return spec[`chain_${asym}`];
  return undefined;
}

function lookupPerChain(spec, asym, defaultValue, batch = undefined, optionsChainIds = undefined) {
  if (spec === undefined || spec === null) return defaultValue;
  if (typeof spec === "number" || Array.isArray(spec) || spec instanceof Map) return spec;
  if (typeof spec === "object") {
    const found = lookupChainEntry(spec, asym, batch, optionsChainIds);
    if (found !== undefined) return found;
  }
  return defaultValue;
}

function resolveResidueMap(spec, asym, batch = undefined, optionsChainIds = undefined) {
  if (spec === undefined || spec === null) return null;
  if (spec instanceof Map) return spec;
  if (typeof spec !== "object" || Array.isArray(spec)) {
    throw new Error("rnaTemplateSlotFromStructure: residueMap must be a Map or plain object");
  }
  const values = Object.values(spec);
  if (values.length === 0) return null;
  // Flat `{ [queryRes]: fileRes }` (scalar values) applies to every mapped chain, matching `Map`;
  // per-chain `{ A: { ... }, B: Map }` (object/Map values) dispatches by chain key.
  const isPerChain = values.some((v) => v !== null && typeof v === "object");
  if (!isPerChain) return spec;
  const found = lookupChainEntry(spec, asym, batch, optionsChainIds);
  return found !== undefined ? found : null;
}

function isNonEmptyResidueMap(spec) {
  if (spec === undefined || spec === null) return false;
  if (spec instanceof Map) return spec.size > 0;
  if (typeof spec !== "object" || Array.isArray(spec)) return true;
  const values = Object.values(spec);
  if (values.length === 0) return false;
  const isPerChain = values.some((v) => v !== null && typeof v === "object");
  if (!isPerChain) return true;
  return values.some((m) => (m instanceof Map ? m.size > 0 : (m !== null && typeof m === "object" && Object.keys(m).length > 0)));
}

/**
 * Extract one Nucleo RNA template slot `{ coords, mask, covered }` from a PDB or mmCIF structure.
 *
 * @param {string} text PDB or mmCIF file contents
 * @param {object} batch featuriseProtein's batch
 * @param {{
 *   chain?: string,
 *   queryChain?: number,
 *   chainMap?: Record<string|number, string>,
 *   chainIds?: string[],
 *   residueOffset?: number | Record<string|number, number>,
 *   residueMap?: Map<number, number> | Record<number, number> | Record<string|number, Map<number, number> | Record<number, number>>,
 *   ranges?: Array<[number, number]> | Record<string|number, Array<[number, number]>>,
 *   allowEmpty?: boolean,
 * }} [options]
 * @returns {{coords: Float32Array, mask: Float32Array, covered: number}}
 */
export function rnaTemplateSlotFromStructure(text, batch, options = {}) {
  const tokens = batch.asymId.length;
  const nPolymer = (batch.chains ?? batch.chainLengths).length;
  const { c1Positions, rnaTemplateChains } = parseStructurePositions(text);
  const rnaTemplateChainSet = new Set(rnaTemplateChains);

  const rnaQueryAsyms = [];
  for (let asym = 0; asym < nPolymer; asym += 1) {
    if ((batch.chainKinds?.[asym] ?? "protein") === "rna") rnaQueryAsyms.push(asym);
  }

  const hasChainMap = options.chainMap !== undefined && options.chainMap !== null;
  const hasChain = options.chain !== undefined && options.chain !== null;
  const hasQueryChain = options.queryChain !== undefined && options.queryChain !== null;

  // Build query RNA asym -> file RNA chain mapping.
  const chainMap = new Map();
  if (hasChainMap) {
    if (typeof options.chainMap !== "object" || Array.isArray(options.chainMap)) {
      throw new Error("rnaTemplateSlotFromStructure: chainMap must map query chains to file chain IDs");
    }
    const entries = [];
    for (const [k, fileChain] of Object.entries(options.chainMap)) {
      const asym = resolveChainKey(k, batch, options.chainIds);
      assertRnaQueryAsym(batch, nPolymer, asym, "chainMap");
      entries.push([asym, fileChain]);
    }
    if (rnaTemplateChains.length === 0) {
      if (options.allowEmpty === true) {
        return { coords: new Float32Array(tokens * 3), mask: new Float32Array(tokens), covered: 0 };
      }
      throw new Error("RNA template structure: no RNA chains with C1' atoms found in template");
    }
    for (const [asym, fileChain] of entries) {
      if (rnaTemplateChainSet.has(fileChain)) chainMap.set(asym, fileChain);
    }
  } else if (hasChain) {
    let asym;
    if (hasQueryChain) {
      asym = options.queryChain;
      assertRnaQueryAsym(batch, nPolymer, asym, "queryChain");
    } else {
      if (rnaQueryAsyms.length === 0) {
        throw new Error("rnaTemplateSlotFromStructure: query has no RNA chains; RNA templates can only condition RNA chains");
      }
      asym = rnaQueryAsyms[0];
    }
    if (rnaTemplateChains.length === 0) {
      if (options.allowEmpty === true) {
        return { coords: new Float32Array(tokens * 3), mask: new Float32Array(tokens), covered: 0 };
      }
      throw new Error("RNA template structure: no RNA chains with C1' atoms found in template");
    }
    if (rnaTemplateChainSet.has(options.chain)) chainMap.set(asym, options.chain);
  } else if (hasQueryChain) {
    const asym = options.queryChain;
    assertRnaQueryAsym(batch, nPolymer, asym, "queryChain");
    if (rnaTemplateChains.length === 0) {
      if (options.allowEmpty === true) {
        return { coords: new Float32Array(tokens * 3), mask: new Float32Array(tokens), covered: 0 };
      }
      throw new Error("RNA template structure: no RNA chains with C1' atoms found in template");
    }
    chainMap.set(asym, rnaTemplateChains[0]);
  } else {
    if (rnaTemplateChains.length === 0) {
      if (options.allowEmpty === true) {
        return { coords: new Float32Array(tokens * 3), mask: new Float32Array(tokens), covered: 0 };
      }
      throw new Error("RNA template structure: no RNA chains with C1' atoms found in template");
    }
    if (rnaQueryAsyms.length === 0) {
      if (options.allowEmpty === true) {
        return { coords: new Float32Array(tokens * 3), mask: new Float32Array(tokens), covered: 0 };
      }
      throw new Error("RNA template structure: query has no RNA chains to condition");
    }
    // First attempt chain-ID matching strictly between RNA query chains and extracted RNA template chains.
    for (const asym of rnaQueryAsyms) {
      const qId = queryChainId(batch, asym, options.chainIds);
      if (qId !== undefined && rnaTemplateChainSet.has(qId)) {
        chainMap.set(asym, qId);
      }
    }
    // Only if 0 RNA query chains matched by chain ID, fall back to positional matching strictly among RNA chains.
    if (chainMap.size === 0) {
      const count = Math.min(rnaQueryAsyms.length, rnaTemplateChains.length);
      for (let i = 0; i < count; i += 1) {
        chainMap.set(rnaQueryAsyms[i], rnaTemplateChains[i]);
      }
    }
  }

  const coords = new Float32Array(tokens * 3);
  const mask = new Float32Array(tokens);
  const expectResMapMatch = isNonEmptyResidueMap(options.residueMap);
  let residueMapMatches = 0;
  let covered = 0;

  for (let t = 0; t < tokens; t += 1) {
    const asym = batch.asymId[t] - 1;
    const fileChain = chainMap.get(asym);
    if (fileChain === undefined) continue;
    const resId = batch.residueIndex[t];
    const ranges = lookupPerChain(options.ranges, asym, null, batch, options.chainIds);
    if (ranges !== null && !ranges.some(([lo, hi]) => resId >= lo && resId <= hi)) continue;

    const rawResMap = resolveResidueMap(options.residueMap, asym, batch, options.chainIds);
    let fileRes;
    if (rawResMap instanceof Map) fileRes = rawResMap.get(resId);
    else if (rawResMap !== null && typeof rawResMap === "object") fileRes = rawResMap[resId];
    else fileRes = resId - lookupPerChain(options.residueOffset, asym, 0, batch, options.chainIds);
    if (fileRes === undefined || fileRes === null) continue;

    const pos = c1Positions.get(`${fileChain}:${fileRes}`);
    if (pos !== undefined) {
      coords[t * 3] = pos[0];
      coords[t * 3 + 1] = pos[1];
      coords[t * 3 + 2] = pos[2];
      mask[t] = 1;
      covered += 1;
      if (rawResMap !== null) residueMapMatches += 1;
    }
  }

  if (expectResMapMatch && residueMapMatches === 0) {
    throw new Error("RNA template residueMap matched 0 tokens; check chain keys and residue numbering");
  }
  if (covered === 0 && options.allowEmpty !== true) {
    throw new Error("RNA template structure mapped 0 tokens; check chain/chainMap, residueOffset, or C1' atoms");
  }
  return { coords, mask, covered };
}

/**
 * Validate and return filled `{ coords, mask }` RNA template slots.
 *
 * Matches upstream `nucleo/data/conditioning/slots.py` (`compacted()` / `n_filled` / `MAX_TEMPLATE_SLOTS = 4`):
 * empty all-masked slots are dropped rather than diluting the slot mean, non-finite mask/coords throw loudly,
 * and more than `MAX_RNA_TEMPLATE_SLOTS` filled slots are refused.
 */
export function normalizeRnaTemplateSlots(slots, tokens) {
  if (slots === undefined || slots === null || slots.length === 0) return [];
  const out = [];
  for (let idx = 0; idx < slots.length; idx += 1) {
    const slot = slots[idx];
    if (slot === undefined || slot === null) continue;
    if (slot.coords === undefined || slot.mask === undefined) {
      throw new Error(`RNA template slot ${idx} must carry { coords, mask } (build with rnaTemplateSlotFromStructure)`);
    }
    if (slot.coords.length !== tokens * 3) {
      throw new Error(`RNA template slot ${idx} coords length ${slot.coords.length} !== ${tokens * 3}`);
    }
    if (slot.mask.length !== tokens) {
      throw new Error(`RNA template slot ${idx} mask length ${slot.mask.length} !== ${tokens}`);
    }
    let filled = false;
    for (let t = 0; t < tokens; t += 1) {
      const m = slot.mask[t];
      if (!Number.isFinite(m)) {
        throw new Error(`RNA template slot ${idx} mask[${t}] is non-finite`);
      }
      if (m > 0) {
        filled = true;
        if (!Number.isFinite(slot.coords[t * 3])
            || !Number.isFinite(slot.coords[t * 3 + 1])
            || !Number.isFinite(slot.coords[t * 3 + 2])) {
          throw new Error(`RNA template slot ${idx} coords for token ${t} contain a non-finite value`);
        }
      }
    }
    if (filled) out.push(slot);
  }
  if (out.length > MAX_RNA_TEMPLATE_SLOTS) {
    throw new Error(`Nucleo supports at most ${MAX_RNA_TEMPLATE_SLOTS} RNA template slots (got ${out.length})`);
  }
  return out;
}

/**
 * Pack one RNA template slot's pairwise C1' geometry as `[tokens * tokens * 2]` float32:
 *   `[binPlusOne, distMasked]` per pair `(i, j)`.
 *
 * `binPlusOne` is `1..39` when `distMasked` falls strictly inside `(lower[b], upper[b])` and `0` otherwise
 * (exact match to `nucleo/model/utils.py:194`: `(x > lower_bins) * (x < upper_bins)`).
 */
export function packRnaTemplateSlot(slot, tokens) {
  const { coords, mask } = slot;
  const packed = new Float32Array(tokens * tokens * 2);
  const lower = new Float32Array(RNA_TEMPLATE_BINS);
  const upper = new Float32Array(RNA_TEMPLATE_BINS);
  for (let b = 0; b < RNA_TEMPLATE_BINS; b += 1) {
    lower[b] = Math.fround(RNA_TEMPLATE_BIN_START + RNA_TEMPLATE_BIN_STEP * b);
    upper[b] = Math.fround(lower[b] + RNA_TEMPLATE_BIN_STEP);
  }
  for (let i = 0; i < tokens; i += 1) {
    const mi = mask[i] > 0 ? 1 : 0;
    if (mi === 0) continue;
    const xi = coords[i * 3];
    const yi = coords[i * 3 + 1];
    const zi = coords[i * 3 + 2];
    for (let j = 0; j < tokens; j += 1) {
      if (!(mask[j] > 0)) continue;
      const p = (i * tokens + j) * 2;
      if (i === j) {
        packed[p] = 0;
        packed[p + 1] = 0;
        continue;
      }
      const dx = Math.fround(xi - coords[j * 3]);
      const dy = Math.fround(yi - coords[j * 3 + 1]);
      const dz = Math.fround(zi - coords[j * 3 + 2]);
      const dist = Math.fround(Math.sqrt(Math.fround(dx * dx + dy * dy + dz * dz)));
      packed[p + 1] = dist;
      let binPlusOne = 0;
      if (dist > lower[0] && dist < upper[RNA_TEMPLATE_BINS - 1]) {
        const guess = Math.floor((dist - RNA_TEMPLATE_BIN_START) / RNA_TEMPLATE_BIN_STEP);
        for (let b = Math.max(0, guess - 1); b <= Math.min(RNA_TEMPLATE_BINS - 1, guess + 1); b += 1) {
          if (dist > lower[b] && dist < upper[b]) { binPlusOne = b + 1; break; }
        }
      }
      packed[p] = binPlusOne;
    }
  }
  return packed;
}
