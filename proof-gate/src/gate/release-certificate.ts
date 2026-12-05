/**
 * Sensitive release-gate sink protected by @gdp-ts/core proofs.
 *
 * Impossible to call without all four compile-time-verified proofs bound to
 * the exact named TableArtifact, PipelineReport, BugSuiteReport, and
 * CompletenessReport being certified.
 */

import type { Named } from "@gdp-ts/core";
import type {
  BugSuiteReport,
  CompletenessReport,
  PipelineReport,
  ReleaseCertificate,
  TableArtifact,
} from "../lib/ids.ts";
import type { StaticAnalysisReleaseProof } from "../policies/release-gate.ts";

export function emitVerifiedReleaseCertificate<T, R, B, C>(
  tables: Named<T, TableArtifact>,
  report: Named<R, PipelineReport>,
  bugs: Named<B, BugSuiteReport>,
  completeness: Named<C, CompletenessReport>,
  proofs: StaticAnalysisReleaseProof<T, R, B, C>,
): ReleaseCertificate {
  return {
    schema: "scalpel.gdp-release-certificate.v1",
    generatedAt: new Date().toISOString(),
    tablesSha256: tables.value.sha256,
    proofs: {
      smtSoundness: proofs.smtSoundness.kind,
      completeness: proofs.completeness.kind,
      falsePositiveFree: proofs.falsePositiveFree.kind,
      zeroFalseNegatives: proofs.zeroFalseNegatives.kind,
    },
    summary: {
      tables: tables.value.totalTables,
      rows: tables.value.totalRows,
      parametricRules: tables.value.totalParametricRules,
      completenessWidth: completeness.value.width,
      completenessEntries: completeness.value.entriesChecked,
      completenessEvaluations: completeness.value.totalConcreteEvaluations,
      safeChecksProven: report.value.deployedSafe,
      falsePositivesEliminated: report.value.eliminatedFalsePositives,
      realBugsCaught: bugs.value.deployedAlarms,
    },
  };
}
