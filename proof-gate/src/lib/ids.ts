/**
 * Branded static-analysis artifact types, SHA-256 content addressing, and strict runtime parsers.
 *
 * Per the gdp-ts recipe: brand each artifact kind here so a TableArtifact can
 * never be confused with a PipelineReport, BugSuiteReport, or CompletenessReport.
 */

import { createHash } from "node:crypto";

declare const TABLE_BRAND: unique symbol;
declare const REPORT_BRAND: unique symbol;
declare const BUG_SUITE_BRAND: unique symbol;
declare const COMPLETENESS_BRAND: unique symbol;

export interface TableEntryRecord {
  readonly smt_verified: boolean;
  readonly independent_audit_verified: boolean;
}

export interface ParametricRuleRecord {
  readonly kind: string;
  readonly smt_verified: boolean;
  readonly independent_audit_verified: boolean;
}

export interface TableRecord {
  readonly domain: string;
  readonly width: number;
  readonly entries: readonly TableEntryRecord[];
  readonly parametricRules: readonly ParametricRuleRecord[];
}

export interface TableArtifact {
  readonly [TABLE_BRAND]: "TableArtifact";
  readonly schema: "scalpel.tables.v1";
  readonly sha256: string;
  readonly rawText: string;
  readonly totalTables: number;
  readonly totalRows: number;
  readonly totalParametricRules: number;
  readonly tables: readonly TableRecord[];
}

export interface LiveSmtAuditResult {
  readonly schema: "scalpel.live-smt-audit.v1";
  readonly tablesSha256: string;
  readonly totalTables: number;
  readonly totalRows: number;
  readonly totalParametricRules: number;
  readonly verifiedItems: number;
  readonly failedItems: number;
  readonly allSound: boolean;
}

export interface PipelineReport {
  readonly [REPORT_BRAND]: "PipelineReport";
  readonly tablesSha256: string;
  readonly baselineChecks: number;
  readonly baselineAlarms: number;
  readonly deployedChecks: number;
  readonly deployedSafe: number;
  readonly deployedAlarms: number;
  readonly deployedUnreachable: number;
  readonly eliminatedFalsePositives: number;
  readonly verifiedEntries: number;
  readonly failedVerifications: number;
  readonly independentAuditorUsed: boolean;
  readonly libraryTables: number;
  readonly libraryRows: number;
  readonly libraryParametricRules: number;
}

export interface BugSuiteReport {
  readonly [BUG_SUITE_BRAND]: "BugSuiteReport";
  readonly schema: "scalpel.bug_suite.v1";
  readonly suite: string;
  readonly tablesSha256: string;
  readonly libraryTables: number;
  readonly libraryRows: number;
  readonly libraryParametricRules: number;
  readonly totalChecks: number;
  readonly baselineAlarms: number;
  readonly deployedAlarms: number;
  readonly baselineAlarmKeys: readonly string[];
  readonly deployedAlarmKeys: readonly string[];
  readonly missedAlarmKeys: readonly string[];
  readonly zeroFalseNegatives: boolean;
}

export interface CompletenessReport {
  readonly [COMPLETENESS_BRAND]: "CompletenessReport";
  readonly schema: "scalpel.completeness.v1";
  readonly width: number;
  readonly entriesChecked: number;
  readonly totalConcreteEvaluations: number;
  readonly exhaustiveEnumerated: boolean;
  readonly errors: readonly string[];
  readonly verified: boolean;
}

export interface ReleaseCertificate {
  readonly schema: "scalpel.gdp-release-certificate.v1";
  readonly generatedAt: string;
  readonly tablesSha256: string;
  readonly proofs: {
    readonly smtSoundness: "SmtSoundnessVerified";
    readonly completeness: "CompletenessVerified";
    readonly falsePositiveFree: "ZeroFalsePositives";
    readonly zeroFalseNegatives: "ZeroFalseNegatives";
  };
  readonly summary: {
    readonly tables: number;
    readonly rows: number;
    readonly parametricRules: number;
    readonly completenessWidth: number;
    readonly completenessEntries: number;
    readonly completenessEvaluations: number;
    readonly safeChecksProven: number;
    readonly falsePositivesEliminated: number;
    readonly realBugsCaught: number;
  };
}

const SHA256_RE = /^[0-9a-f]{64}$/;

export function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function asRecord(v: unknown, label: string): Record<string, unknown> {
  if (typeof v !== "object" || v === null || Array.isArray(v)) {
    throw new Error(`Expected object for ${label}`);
  }
  return v as Record<string, unknown>;
}

function asNumber(v: unknown, label: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) {
    throw new Error(`Expected finite number for ${label}`);
  }
  return v;
}

function asBoolean(v: unknown, label: string): boolean {
  if (typeof v !== "boolean") {
    throw new Error(`Expected boolean for ${label}`);
  }
  return v;
}

function asString(v: unknown, label: string): string {
  if (typeof v !== "string") {
    throw new Error(`Expected string for ${label}`);
  }
  return v;
}

function asSha256(v: unknown, label: string): string {
  const s = asString(v, label);
  if (!SHA256_RE.test(s)) {
    throw new Error(`Expected 64-char hex SHA-256 for ${label}, got ${s}`);
  }
  return s;
}

function asStringArray(v: unknown, label: string): string[] {
  if (!Array.isArray(v)) {
    throw new Error(`Expected string array for ${label}`);
  }
  return v.map((item, idx) => asString(item, `${label}[${idx}]`));
}

export function parseTableArtifactFromText(rawText: string): TableArtifact {
  const raw = JSON.parse(rawText) as unknown;
  const computedSha256 = sha256Hex(rawText);
  const obj = asRecord(raw, "tables.json");
  const schema = asString(obj["schema"], "tables.schema");
  if (schema !== "scalpel.tables.v1") {
    throw new Error(`Unsupported tables schema: ${schema}`);
  }
  const summary = asRecord(obj["summary"], "tables.summary");
  const rawTables = obj["tables"];
  if (!Array.isArray(rawTables)) {
    throw new Error("Expected array for tables.tables");
  }
  const tables: TableRecord[] = rawTables.map((t, idx) => {
    const tr = asRecord(t, `tables[${idx}]`);
    const rawEntries = tr["entries"];
    if (!Array.isArray(rawEntries)) {
      throw new Error(`Expected array for tables[${idx}].entries`);
    }
    const entries: TableEntryRecord[] = rawEntries.map((e, j) => {
      const er = asRecord(e, `tables[${idx}].entries[${j}]`);
      return {
        smt_verified: asBoolean(er["smt_verified"], `tables[${idx}].entries[${j}].smt_verified`),
        independent_audit_verified: asBoolean(
          er["independent_audit_verified"],
          `tables[${idx}].entries[${j}].independent_audit_verified`,
        ),
      };
    });

    const rawParamRules = tr["parametric_rules"] ?? [];
    if (!Array.isArray(rawParamRules)) {
      throw new Error(`Expected array for tables[${idx}].parametric_rules`);
    }
    const parametricRules: ParametricRuleRecord[] = rawParamRules.map((pr, k) => {
      const prr = asRecord(pr, `tables[${idx}].parametric_rules[${k}]`);
      return {
        kind: asString(prr["kind"], `tables[${idx}].parametric_rules[${k}].kind`),
        smt_verified: asBoolean(
          prr["smt_verified"],
          `tables[${idx}].parametric_rules[${k}].smt_verified`,
        ),
        independent_audit_verified: asBoolean(
          prr["independent_audit_verified"],
          `tables[${idx}].parametric_rules[${k}].independent_audit_verified`,
        ),
      };
    });

    return {
      domain: asString(tr["domain"], `tables[${idx}].domain`),
      width: asNumber(tr["width"], `tables[${idx}].width`),
      entries,
      parametricRules,
    };
  });

  return {
    schema: "scalpel.tables.v1",
    sha256: computedSha256,
    rawText,
    totalTables: asNumber(summary["total_tables"], "tables.summary.total_tables"),
    totalRows: asNumber(summary["total_rows"], "tables.summary.total_rows"),
    totalParametricRules: asNumber(
      summary["total_parametric_rules"] ?? 0,
      "tables.summary.total_parametric_rules",
    ),
    tables,
  } as unknown as TableArtifact;
}

export function parseLiveSmtAuditResult(rawText: string): LiveSmtAuditResult {
  const obj = asRecord(JSON.parse(rawText) as unknown, "live-smt-audit");
  const schema = asString(obj["schema"], "live-smt-audit.schema");
  if (schema !== "scalpel.live-smt-audit.v1") {
    throw new Error(`Unsupported live audit schema: ${schema}`);
  }
  return {
    schema: "scalpel.live-smt-audit.v1",
    tablesSha256: asSha256(obj["tables_sha256"], "live-smt-audit.tables_sha256"),
    totalTables: asNumber(obj["total_tables"], "live-smt-audit.total_tables"),
    totalRows: asNumber(obj["total_rows"], "live-smt-audit.total_rows"),
    totalParametricRules: asNumber(
      obj["total_parametric_rules"],
      "live-smt-audit.total_parametric_rules",
    ),
    verifiedItems: asNumber(obj["verified_items"], "live-smt-audit.verified_items"),
    failedItems: asNumber(obj["failed_items"], "live-smt-audit.failed_items"),
    allSound: asBoolean(obj["all_sound"], "live-smt-audit.all_sound"),
  };
}

export function parsePipelineReport(raw: unknown): PipelineReport {
  const obj = asRecord(raw, "report.json");
  const baseline = asRecord(obj["baseline"], "report.baseline");
  const deployed = asRecord(obj["deployed"], "report.deployed");
  const funnel = asRecord(obj["funnel"], "report.funnel");
  const libSum = asRecord(obj["library_summary"], "report.library_summary");

  return {
    tablesSha256: asSha256(libSum["tables_sha256"], "library_summary.tables_sha256"),
    baselineChecks: asNumber(baseline["total_checks"], "baseline.total_checks"),
    baselineAlarms: asNumber(baseline["alarms"], "baseline.alarms"),
    deployedChecks: asNumber(deployed["total_checks"], "deployed.total_checks"),
    deployedSafe: asNumber(deployed["safe"], "deployed.safe"),
    deployedAlarms: asNumber(deployed["alarms"], "deployed.alarms"),
    deployedUnreachable: asNumber(deployed["unreachable"] ?? 0, "deployed.unreachable"),
    eliminatedFalsePositives: asNumber(
      obj["eliminated_false_positives"],
      "eliminated_false_positives",
    ),
    verifiedEntries: asNumber(funnel["verified_entries"], "funnel.verified_entries"),
    failedVerifications: asNumber(funnel["failed_verifications"], "funnel.failed_verifications"),
    independentAuditorUsed: asBoolean(
      funnel["independent_auditor_used"],
      "funnel.independent_auditor_used",
    ),
    libraryTables: asNumber(libSum["total_tables"], "library_summary.total_tables"),
    libraryRows: asNumber(libSum["total_rows"], "library_summary.total_rows"),
    libraryParametricRules: asNumber(
      libSum["total_parametric_rules"] ?? 0,
      "library_summary.total_parametric_rules",
    ),
  } as unknown as PipelineReport;
}

export function parseBugSuiteReport(raw: unknown): BugSuiteReport {
  const obj = asRecord(raw, "bug_suite.json");
  const schema = asString(obj["schema"], "bug_suite.schema");
  if (schema !== "scalpel.bug_suite.v1") {
    throw new Error(`Unsupported bug suite schema: ${schema}`);
  }
  return {
    schema: "scalpel.bug_suite.v1",
    suite: asString(obj["suite"], "bug_suite.suite"),
    tablesSha256: asSha256(obj["tables_sha256"], "bug_suite.tables_sha256"),
    libraryTables: asNumber(obj["library_tables"], "bug_suite.library_tables"),
    libraryRows: asNumber(obj["library_rows"], "bug_suite.library_rows"),
    libraryParametricRules: asNumber(
      obj["library_parametric_rules"] ?? 0,
      "bug_suite.library_parametric_rules",
    ),
    totalChecks: asNumber(obj["total_checks"], "bug_suite.total_checks"),
    baselineAlarms: asNumber(obj["baseline_alarms"], "bug_suite.baseline_alarms"),
    deployedAlarms: asNumber(obj["deployed_alarms"], "bug_suite.deployed_alarms"),
    baselineAlarmKeys: asStringArray(obj["baseline_alarm_keys"], "bug_suite.baseline_alarm_keys"),
    deployedAlarmKeys: asStringArray(obj["deployed_alarm_keys"], "bug_suite.deployed_alarm_keys"),
    missedAlarmKeys: asStringArray(obj["missed_alarm_keys"], "bug_suite.missed_alarm_keys"),
    zeroFalseNegatives: asBoolean(obj["zero_false_negatives"], "bug_suite.zero_false_negatives"),
  } as unknown as BugSuiteReport;
}

export function parseCompletenessReport(raw: unknown): CompletenessReport {
  const obj = asRecord(raw, "completeness.json");
  const schema = asString(obj["schema"], "completeness.schema");
  if (schema !== "scalpel.completeness.v1") {
    throw new Error(`Unsupported completeness schema: ${schema}`);
  }
  const errors = asStringArray(obj["errors"], "completeness.errors");
  return {
    schema: "scalpel.completeness.v1",
    width: asNumber(obj["width"], "completeness.width"),
    entriesChecked: asNumber(obj["entries_checked"], "completeness.entries_checked"),
    totalConcreteEvaluations: asNumber(
      obj["total_concrete_evaluations"],
      "completeness.total_concrete_evaluations",
    ),
    exhaustiveEnumerated: asBoolean(
      obj["exhaustive_enumerated"],
      "completeness.exhaustive_enumerated",
    ),
    errors,
    verified: asBoolean(obj["verified"], "completeness.verified"),
  } as unknown as CompletenessReport;
}

export function parseJsonUnknown(text: string): unknown {
  return JSON.parse(text) as unknown;
}
