/**
 * Trusted prover module: SmtSoundnessVerified<T>.
 *
 * Does NOT blindly trust `"smt_verified": true` JSON booleans:
 *   1. Validates table structure, SHA-256 integrity, and two-tier verification stamps.
 *   2. Invokes `python3 -m scalpel.cli audit-tables` LIVE on the exact `tables.json`
 *      payload to re-prove every lookup row and parametric rule via Bitwuzla SMT +
 *      the independent 2w-bit LangRef + concrete auditor, verifying the audited
 *      SHA-256 matches `tables.value.sha256`.
 */

import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineProof, type Named, type Proof } from "@gdp-ts/core";
import { parseLiveSmtAuditResult, type TableArtifact } from "../lib/ids.ts";

const SmtSoundnessVerified = defineProof("SmtSoundnessVerified");

export interface SmtSoundnessVerified<T> extends Proof<"SmtSoundnessVerified", [T]> {}

function runLiveBitwuzlaAudit(artifact: TableArtifact): boolean {
  const workDir = mkdtempSync(join(tmpdir(), "scalpel-gdp-audit-"));
  try {
    const tmpTablesPath = join(workDir, "tables.json");
    writeFileSync(tmpTablesPath, artifact.rawText, "utf8");

    const proc = spawnSync(
      "python3",
      ["-m", "scalpel.cli", "audit-tables", "--tables", tmpTablesPath],
      { encoding: "utf8", timeout: 60_000 },
    );
    if (proc.status !== 0 || !proc.stdout) {
      return false;
    }
    const audit = parseLiveSmtAuditResult(proc.stdout.trim());
    const expectedTotal = artifact.totalRows + artifact.totalParametricRules;
    return (
      audit.allSound &&
      audit.failedItems === 0 &&
      audit.tablesSha256 === artifact.sha256 &&
      audit.totalTables === artifact.totalTables &&
      audit.totalRows === artifact.totalRows &&
      audit.totalParametricRules === artifact.totalParametricRules &&
      audit.verifiedItems === expectedTotal
    );
  } catch {
    return false;
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

export function proveSmtSoundness<T>(
  tables: Named<T, TableArtifact>,
): SmtSoundnessVerified<T> | null {
  const artifact = tables.value;
  const totalItems = artifact.totalRows + artifact.totalParametricRules;
  if (artifact.totalTables <= 0 || totalItems <= 0) {
    return null;
  }
  if (artifact.tables.length !== artifact.totalTables) {
    return null;
  }
  let countedRows = 0;
  let countedParamRules = 0;
  for (const tbl of artifact.tables) {
    if (tbl.entries.length === 0 && tbl.parametricRules.length === 0) {
      return null;
    }
    for (const entry of tbl.entries) {
      if (!entry.smt_verified || !entry.independent_audit_verified) {
        return null;
      }
      countedRows += 1;
    }
    for (const pr of tbl.parametricRules) {
      if (!pr.smt_verified || !pr.independent_audit_verified) {
        return null;
      }
      countedParamRules += 1;
    }
  }
  if (
    countedRows !== artifact.totalRows ||
    countedParamRules !== artifact.totalParametricRules
  ) {
    return null;
  }

  // Re-run Bitwuzla SMT + independent 2w-bit LangRef auditor live on the exact artifact bytes
  if (!runLiveBitwuzlaAudit(artifact)) {
    return null;
  }

  return SmtSoundnessVerified.prove(tables);
}
