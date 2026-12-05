import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { verifyStaticAnalysisBundle } from "./ci-verify.ts";
import {
  parseBugSuiteReport,
  parseCompletenessReport,
  parsePipelineReport,
  parseTableArtifactFromText,
} from "./lib/ids.ts";

/**
 * Real, Bitwuzla-verifiable 8-bit `and(x0, sub(x0, 1)) -> ???????0` table JSON
 * (ZERO mocked stub tables: `proveSmtSoundness` runs Bitwuzla + 2w-bit LangRef auditor live!).
 */
function buildRealTableJson(opts?: {
  smtVerified?: boolean;
  indVerified?: boolean;
  unsoundOnesBit?: number;
  extraDummyRow?: boolean;
}): string {
  const smtV = opts?.smtVerified ?? true;
  const indV = opts?.indVerified ?? true;
  const onesOut = opts?.unsoundOnesBit ?? 0;

  const entry1 = {
    hit_count: 5,
    independent_audit_verified: indV,
    inputs: [
      { domain: "kb", is_bottom: false, ones: 0, str: "????????", width: 8, zeros: 0 },
      { domain: "kb", is_bottom: false, ones: 1, str: "00000001", width: 8, zeros: 254 },
    ],
    output: { domain: "kb", is_bottom: false, ones: onesOut, str: "???????0", width: 8, zeros: 1 },
    seq_output: { domain: "kb", is_bottom: false, ones: 0, str: "????????", width: 8, zeros: 0 },
    smt_verified: smtV,
  };

  const entries = opts?.extraDummyRow
    ? [
        entry1,
        {
          ...entry1,
          inputs: [
            { domain: "kb", is_bottom: false, ones: 0, str: "0???????", width: 8, zeros: 128 },
            { domain: "kb", is_bottom: false, ones: 1, str: "00000001", width: 8, zeros: 254 },
          ],
          output: {
            domain: "kb",
            is_bottom: false,
            ones: 0,
            str: "0??????0",
            width: 8,
            zeros: 129,
          },
        },
      ]
    : [entry1];

  const payload = {
    schema: "scalpel.tables.v1",
    summary: {
      total_parametric_rules: 0,
      total_rows: entries.length,
      total_tables: 1,
    },
    tables: [
      {
        domain: "kb",
        entries,
        parametric_rules: [],
        pattern: {
          expr: "and(x0, sub(x0, x1))",
          inputs: [
            { name: "x0", ty: "iN" },
            { name: "x1", ty: "iN" },
          ],
          nodes: [
            { args: ["x0", "x1"], id: "v0", op: "sub", ty: "iN" },
            { args: ["x0", "v0"], id: "v1", op: "and", ty: "iN" },
          ],
          root: "v1",
        },
        stats: { observed_inputs: 1 },
        width: 8,
      },
    ],
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

const SIX_BUG_KEYS = [
  "bug_oob_off_by_one:13:buffer-oob:%p1",
  "bug_oob_off_by_one:14:buffer-oob:%p2",
  "bug_div_by_zero:20:div-by-zero:%div",
  "bug_shift_ub_32:26:shift-ub:%shl",
  "bug_insufficient_alignment:32:alignment:call",
  "bug_false_assertion:39:assert-violation:call",
];

function makeValidFixtures() {
  const tablesText = buildRealTableJson();
  const tables = parseTableArtifactFromText(tablesText);
  const report = parsePipelineReport({
    baseline: { total_checks: 38, alarms: 32 },
    deployed: { total_checks: 38, safe: 38, alarms: 0, unreachable: 0 },
    eliminated_false_positives: 32,
    funnel: {
      verified_entries: 1,
      failed_verifications: 0,
      independent_auditor_used: true,
    },
    library_summary: {
      tables_sha256: tables.sha256,
      total_tables: 1,
      total_rows: 1,
      total_parametric_rules: 0,
    },
  });
  const bugs = parseBugSuiteReport({
    schema: "scalpel.bug_suite.v1",
    suite: "true_bugs.c",
    tables_sha256: tables.sha256,
    library_tables: 1,
    library_rows: 1,
    library_parametric_rules: 0,
    total_checks: 7,
    baseline_alarms: 6,
    deployed_alarms: 6,
    baseline_alarm_keys: SIX_BUG_KEYS,
    deployed_alarm_keys: SIX_BUG_KEYS,
    missed_alarm_keys: [],
    zero_false_negatives: true,
  });
  const completeness = parseCompletenessReport({
    schema: "scalpel.completeness.v1",
    width: 3,
    entries_checked: 32,
    total_concrete_evaluations: 450_000,
    exhaustive_enumerated: true,
    errors: [],
    verified: true,
  });
  return { tables, report, bugs, completeness };
}

describe("@gdp-ts/core static analysis release proof gate", () => {
  it("mints all four proofs via live Bitwuzla audit and SHA-256 binding for valid evidence", () => {
    const { tables, report, bugs, completeness } = makeValidFixtures();
    const cert = verifyStaticAnalysisBundle(tables, report, bugs, completeness);
    assert.equal(cert.schema, "scalpel.gdp-release-certificate.v1");
    assert.equal(cert.tablesSha256, tables.sha256);
    assert.deepEqual(cert.proofs, {
      smtSoundness: "SmtSoundnessVerified",
      completeness: "CompletenessVerified",
      falsePositiveFree: "ZeroFalsePositives",
      zeroFalseNegatives: "ZeroFalseNegatives",
    });
    assert.equal(cert.summary.falsePositivesEliminated, 32);
    assert.equal(cert.summary.realBugsCaught, 6);
  });

  it("catches forged smt_verified=true JSON with an unsound row via live Bitwuzla re-audit", () => {
    // Claim bit 1 is always 1 (`ones: 2`) on `x & (x - 1)` — UNSOUND for x = 1!
    // Even with smt_verified=true, independent_audit_verified=true, and matching SHA-256,
    // proveSmtSoundness runs Bitwuzla live and rejects the forged table!
    const forgedText = buildRealTableJson({
      smtVerified: true,
      indVerified: true,
      unsoundOnesBit: 2,
    });
    const forgedTables = parseTableArtifactFromText(forgedText);
    const { completeness } = makeValidFixtures();
    const matchingReport = parsePipelineReport({
      baseline: { total_checks: 38, alarms: 32 },
      deployed: { total_checks: 38, safe: 38, alarms: 0, unreachable: 0 },
      eliminated_false_positives: 32,
      funnel: {
        verified_entries: 1,
        failed_verifications: 0,
        independent_auditor_used: true,
      },
      library_summary: {
        tables_sha256: forgedTables.sha256,
        total_tables: 1,
        total_rows: 1,
        total_parametric_rules: 0,
      },
    });
    const matchingBugs = parseBugSuiteReport({
      schema: "scalpel.bug_suite.v1",
      suite: "true_bugs.c",
      tables_sha256: forgedTables.sha256,
      library_tables: 1,
      library_rows: 1,
      library_parametric_rules: 0,
      total_checks: 7,
      baseline_alarms: 6,
      deployed_alarms: 6,
      baseline_alarm_keys: SIX_BUG_KEYS,
      deployed_alarm_keys: SIX_BUG_KEYS,
      missed_alarm_keys: [],
      zero_false_negatives: true,
    });

    assert.throws(
      () =>
        verifyStaticAnalysisBundle(forgedTables, matchingReport, matchingBugs, completeness),
      /SmtSoundnessVerified/,
    );
  });

  it("rejects CompletenessReport if exhaustive_enumerated is false or evaluations too low", () => {
    const { tables, report, bugs } = makeValidFixtures();
    const shortcutComp = parseCompletenessReport({
      schema: "scalpel.completeness.v1",
      width: 3,
      entries_checked: 32,
      total_concrete_evaluations: 500,
      exhaustive_enumerated: false,
      errors: [],
      verified: true,
    });
    assert.throws(
      () => verifyStaticAnalysisBundle(tables, report, bugs, shortcutComp),
      /CompletenessVerified/,
    );
  });

  it("rejects swapped tables.json with identical table/row counts via SHA-256 mismatch", () => {
    const { tables, completeness } = makeValidFixtures();
    const otherSha = "a".repeat(64);
    const mismatchedReport = parsePipelineReport({
      baseline: { total_checks: 38, alarms: 32 },
      deployed: { total_checks: 38, safe: 38, alarms: 0, unreachable: 0 },
      eliminated_false_positives: 32,
      funnel: {
        verified_entries: 1,
        failed_verifications: 0,
        independent_auditor_used: true,
      },
      library_summary: {
        tables_sha256: otherSha,
        total_tables: 1,
        total_rows: 1,
        total_parametric_rules: 0,
      },
    });
    const { bugs } = makeValidFixtures();
    assert.throws(
      () => verifyStaticAnalysisBundle(tables, mismatchedReport, bugs, completeness),
      /ZeroFalsePositives/,
    );
  });

  it("rejects bug_suite.json when alarm count is 6===6 but one baseline bug was replaced", () => {
    const { tables, report, completeness } = makeValidFixtures();
    const swappedBugKeys = [...SIX_BUG_KEYS.slice(0, 5), "spurious_other_fn:99:buffer-oob:%x"];
    const sneakyBugs = parseBugSuiteReport({
      schema: "scalpel.bug_suite.v1",
      suite: "true_bugs.c",
      tables_sha256: tables.sha256,
      library_tables: 1,
      library_rows: 1,
      library_parametric_rules: 0,
      total_checks: 7,
      baseline_alarms: 6,
      deployed_alarms: 6,
      baseline_alarm_keys: SIX_BUG_KEYS,
      deployed_alarm_keys: swappedBugKeys,
      missed_alarm_keys: [],
      zero_false_negatives: true,
    });
    assert.throws(
      () => verifyStaticAnalysisBundle(tables, report, sneakyBugs, completeness),
      /ZeroFalseNegatives/,
    );
  });

  it("rejects bug_suite.json bound to a different tables_sha256", () => {
    const { tables, report, completeness } = makeValidFixtures();
    const unboundBugs = parseBugSuiteReport({
      schema: "scalpel.bug_suite.v1",
      suite: "true_bugs.c",
      tables_sha256: "b".repeat(64),
      library_tables: 1,
      library_rows: 1,
      library_parametric_rules: 0,
      total_checks: 7,
      baseline_alarms: 6,
      deployed_alarms: 6,
      baseline_alarm_keys: SIX_BUG_KEYS,
      deployed_alarm_keys: SIX_BUG_KEYS,
      missed_alarm_keys: [],
      zero_false_negatives: true,
    });
    assert.throws(
      () => verifyStaticAnalysisBundle(tables, report, unboundBugs, completeness),
      /ZeroFalseNegatives/,
    );
  });
});
