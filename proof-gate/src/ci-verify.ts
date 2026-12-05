/**
 * Live CI proof-carrying static analysis verification runner.
 *
 * Reads artifacts produced by `scalpel demo --out <dir>` and
 * `scalpel verify-completeness --json <dir>/completeness.json`, binds each
 * artifact to an opaque compile-time name via `@gdp-ts/core`'s `name()`, runs
 * all four trusted provers (including live Bitwuzla + 2w-bit LangRef SMT re-audit
 * and SHA-256 cross-artifact verification), and emits `<dir>/gdp-release-certificate.json`.
 */

import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { name } from "@gdp-ts/core";
import { emitVerifiedReleaseCertificate } from "./gate/release-certificate.ts";
import {
  type BugSuiteReport,
  type CompletenessReport,
  type PipelineReport,
  type ReleaseCertificate,
  type TableArtifact,
  parseBugSuiteReport,
  parseCompletenessReport,
  parseJsonUnknown,
  parsePipelineReport,
  parseTableArtifactFromText,
} from "./lib/ids.ts";
import { proveCompletenessVerified } from "./proofs/completeness.ts";
import { proveFalsePositiveFree } from "./proofs/false-positive-free.ts";
import { proveSmtSoundness } from "./proofs/smt-soundness.ts";
import { proveZeroFalseNegatives } from "./proofs/zero-false-negatives.ts";

export function verifyStaticAnalysisBundle(
  rawTables: TableArtifact,
  rawReport: PipelineReport,
  rawBugs: BugSuiteReport,
  rawCompleteness: CompletenessReport,
): ReleaseCertificate {
  return name(rawTables, rawReport, rawBugs, (tables, report, bugs) =>
    name(rawCompleteness, (completeness) => {
      const smtSoundness = proveSmtSoundness(tables);
      if (!smtSoundness) {
        throw new Error(
          "PROOF FAILED: SmtSoundnessVerified — live Bitwuzla/2w-bit audit or row metadata failed",
        );
      }
      const completenessProof = proveCompletenessVerified(completeness);
      if (!completenessProof) {
        throw new Error(
          "PROOF FAILED: CompletenessVerified — exhaustive completeness enumeration failed",
        );
      }
      const falsePositiveFree = proveFalsePositiveFree(tables, report);
      if (!falsePositiveFree) {
        throw new Error(
          "PROOF FAILED: ZeroFalsePositives — alarms remain or SHA-256 / summary mismatch",
        );
      }
      const zeroFalseNegatives = proveZeroFalseNegatives(tables, bugs);
      if (!zeroFalseNegatives) {
        throw new Error(
          "PROOF FAILED: ZeroFalseNegatives — SHA-256 mismatch or alarm-set inclusion failed on true_bugs.c",
        );
      }
      return emitVerifiedReleaseCertificate(tables, report, bugs, completeness, {
        smtSoundness,
        completeness: completenessProof,
        falsePositiveFree,
        zeroFalseNegatives,
      });
    }),
  );
}

function loadJson(dir: string, filename: string): unknown {
  const fullPath = resolve(dir, filename);
  return parseJsonUnknown(readFileSync(fullPath, "utf8"));
}

const isMain = process.argv[1]?.endsWith("ci-verify.ts") ?? false;
if (isMain) {
  const outDir = process.argv[2] ?? "../out";
  const rawTablesText = readFileSync(resolve(outDir, "tables.json"), "utf8");
  const tables = parseTableArtifactFromText(rawTablesText);
  const report = parsePipelineReport(loadJson(outDir, "report.json"));
  const bugs = parseBugSuiteReport(loadJson(outDir, "bug_suite.json"));
  const completeness = parseCompletenessReport(loadJson(outDir, "completeness.json"));

  const cert = verifyStaticAnalysisBundle(tables, report, bugs, completeness);
  const certPath = resolve(outDir, "gdp-release-certificate.json");
  writeFileSync(certPath, `${JSON.stringify(cert, null, 2)}\n`, "utf8");

  console.log("PASS [@gdp-ts/core CI Proof Gate]");
  console.log(`  Proofs minted   : ${Object.values(cert.proofs).join(", ")}`);
  console.log(`  Tables SHA-256  : ${cert.tablesSha256}`);
  console.log(
    `  Tables / items  : ${cert.summary.tables} tables, ${cert.summary.rows} rows, ${cert.summary.parametricRules} parametric rules (live SMT audited)`,
  );
  console.log(
    `  Completeness    : ${cert.summary.completenessEntries} entries (${cert.summary.completenessEvaluations.toLocaleString()} concrete evals at width ${cert.summary.completenessWidth})`,
  );
  console.log(
    `  Safe checks     : ${cert.summary.safeChecksProven} proven safe (${cert.summary.falsePositivesEliminated} false positives eliminated)`,
  );
  console.log(
    `  Soundness check : ${cert.summary.realBugsCaught} real vulnerabilities caught (100% alarm-set inclusion)`,
  );
  console.log(`  Certificate     : ${certPath}`);
}
