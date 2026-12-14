"""
query_engine.py
Credit Risk Query Engine: intent routing, SQL generation, validation, execution
and response generation for the credit-risk portfolio database.

The Streamlit app (app.py) imports run_pipeline and the helpers from here.
"""

import os
import re
import json
import sqlite3

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Models (set by configure_models; kept as module globals so every tool shares them)
# ---------------------------------------------------------------------------
llm = None             # generator: intent, SQL generation, retry, narrative
evaluator_llm = None   # independent reviewer: SQL relevance check

GENERATOR_MODEL = "gpt-4o-mini"
EVALUATOR_MODEL = "gpt-4o"


def configure_models(api_key=None, base_url=None):
    """Create the generator and evaluator LLMs (two different models on purpose)."""
    global llm, evaluator_llm
    from langchain_openai import ChatOpenAI

    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    if base_url:
        os.environ["OPENAI_BASE_URL"] = base_url

    llm = ChatOpenAI(model=GENERATOR_MODEL, temperature=0)
    evaluator_llm = ChatOpenAI(model=EVALUATOR_MODEL, temperature=0)
    return llm, evaluator_llm


def open_database(db_path):
    """Open the SQLite database read-only. check_same_thread=False lets Streamlit reuse it."""
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)


# ---------------------------------------------------------------------------
# Schema and verified query library
# ---------------------------------------------------------------------------
DATABASE_SCHEMA = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""

VERIFIED_QUERY_LIBRARY = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': """
SELECT
    s.sector_name,
    ROUND(SUM(l.total_outstanding) / 1000000.0, 2) AS total_outstanding_mn,
    ROUND(SUM(CASE WHEN l.asset_classification IN ('Substandard', 'Doubtful', 'Loss')
                   THEN l.total_outstanding ELSE 0 END) / 1000000.0, 2) AS npa_amount_mn
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
GROUP BY s.sector_name
ORDER BY total_outstanding_mn DESC
""",
    },
    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': """
SELECT
    loan_category,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master
GROUP BY loan_category
ORDER BY total_outstanding_mn DESC
""",
    },
    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': """
SELECT
    ifrs9_stage,
    COUNT(*) AS loan_count,
    ROUND(SUM(ead_amount) / 1000000.0, 2) AS total_ead_mn,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage
ORDER BY ifrs9_stage
""",
    },
    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': """
SELECT
    s.sector_name,
    ROUND(AVG(p.provision_coverage_ratio), 2) AS avg_coverage_ratio_pct
FROM provisioning p
JOIN loan_master l ON p.loan_account_number = l.loan_account_number
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY s.sector_name
ORDER BY avg_coverage_ratio_pct DESC
""",
    },
    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': """
SELECT
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
ORDER BY l.total_outstanding DESC
LIMIT 10
""",
    },
    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': """
SELECT
    group_name,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_exposure_mn
FROM loan_master
WHERE group_name IS NOT NULL
GROUP BY group_name
ORDER BY total_exposure_mn DESC
LIMIT 5
""",
    },
    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': """
SELECT
    l.loan_account_number,
    l.borrower_name,
    s.sector_name,
    ROUND(l.total_outstanding / 1000000.0, 2) AS total_outstanding_mn,
    l.days_past_due,
    l.asset_classification
FROM loan_master l
JOIN sector_master s ON l.sector_code = s.sector_code
WHERE l.days_past_due > 0
ORDER BY l.days_past_due DESC
""",
    },
    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': """
SELECT
    CASE
        WHEN days_past_due = 0 THEN '0 (Current)'
        WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
        ELSE '90+'
    END AS dpd_bucket,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 2) AS total_outstanding_mn
FROM loan_master
GROUP BY dpd_bucket
ORDER BY MIN(days_past_due)
""",
    },
    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': """
SELECT
    borrower_id,
    previous_rating,
    internal_rating AS current_rating,
    pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30'
  AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC
""",
    },
    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': """
SELECT
    reporting_date,
    ROUND(SUM(ecl_amount) / 1000000.0, 2) AS total_ecl_mn
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date
""",
    },
}


# ---------------------------------------------------------------------------
# Tool 1: Intent classification
# ---------------------------------------------------------------------------
def classify_intent(user_question, query_library):
    """Decide whether a question maps to a verified template or needs generated SQL."""

    library_descriptions = "\n".join(
        [f"{qid}: {entry['description']}" for qid, entry in query_library.items()]
    )

    classification_prompt = f"""
You are the intent router for a commercial-lending credit-risk query engine at a bank.
Decide whether a user's question can be answered by ONE of the pre-approved verified
query templates, or needs freshly generated SQL.

### HOW TO DECIDE (follow these steps)
Step 1. Identify what the question needs: the METRIC(S), the GROUPING (sector, loan category,
        IFRS 9 stage, DPD bucket, borrower, quarter...), any FILTER, and the TIME period.
Step 2. For each template, check whether its result already contains those metrics and that
        grouping and time period. If it does, the template covers the question.
Step 3. A question that asks about ONE value of the template's grouping (for example one
        sector, one loan category, one stage) IS covered. The template returns every value, and
        the answer is simply that one row. Do not treat this as a missing filter.
Step 4. The template does NOT cover the question only if the question needs something the
        template lacks: a metric not in it (e.g., interest rate), a segment defined by a column
        the template does not return or group by (e.g., restructured loans), a different
        grouping or time dimension, or several analyses combined.
Step 5. If a template covers the question, choose "verified". Otherwise choose "generated".
        Do not answer the question. Only classify it.

### EXAMPLES
Question: "What are our total outstanding and NPA amounts in the Infrastructure sector?"
Decision: verified, VQ1. The sector breakdown returns every sector with total outstanding
and NPA, so Infrastructure is one row of it.

Question: "What is the average interest rate by sector?"
Decision: generated. Interest rate is not a metric in any template.

Question: "Which loans are restructured and how many are impaired?"
Decision: generated. Restructured status is not a column in any template.

### USER QUESTION
{user_question}

### VERIFIED QUERY LIBRARY
{library_descriptions}

### OUTPUT

Return ONLY a valid JSON dictionary with these exact keys:
{{
  "route": "verified" or "generated",
  "query_id": "VQ1" or "VQ2" ... "VQ10" or null,
  "match_reason": "one short sentence explaining the decision"
}}
Use null for query_id when the route is "generated".
Do not include any other text.
"""

    response = llm.invoke(classification_prompt).content.strip()

    json_match = re.search(r"\{.*\}", response, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            # Safety net: a "verified" route must point to a template that exists
            if result.get("route") == "verified" and result.get("query_id") not in query_library:
                return {"route": "generated", "query_id": None,
                        "match_reason": "Model returned an unknown template ID; falling back to generation"}
            if result.get("route") == "generated":
                result["query_id"] = None
            return result
        except json.JSONDecodeError:
            pass
    return {"route": "generated", "query_id": None, "match_reason": "Could not parse classification"}


# ---------------------------------------------------------------------------
# Tool 2: Query generation
# ---------------------------------------------------------------------------
def _clean_sql(text):
    """Strip markdown fences the model may wrap around SQL."""
    text = re.sub(r"^```sql\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
    text = re.sub(r"^```\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    return text


def generate_query(user_question, schema_context):
    """Generate a read-only SQLite query for a question no verified template covers."""

    generation_prompt = f"""
You are a senior credit-risk data analyst writing SQL for a commercial lending portfolio
stored in SQLite. Write ONE read-only SQL query that answers the user's question.

### RULES
1. Output a single SELECT statement (a WITH ... SELECT is allowed). Never use INSERT, UPDATE,
   DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, or multiple statements.
2. Use SQLite syntax only, and only the tables and columns in the schema below. Never
   invent a table or column name.
3. Join tables using the keys in the schema:
   loan_master.sector_code = sector_master.sector_code
   provisioning.loan_account_number = loan_master.loan_account_number
   borrower_rating.borrower_id = loan_master.borrower_id
4. NPA (non-performing) means: asset_classification IN ('Substandard', 'Doubtful', 'Loss').
   "Impaired" loans means IFRS 9 Stage 3 (provisioning.ifrs9_stage = 3) at the latest
   reporting date unless the question says otherwise.
5. For "latest" or "current" provisioning questions, filter reporting_date = '2025-09-30'.
   For "latest" rating questions, filter rating_date = '2025-09-30'.
   For trends over time, use all available dates and order them chronologically.
6. Dollar amounts are in USD. Show large amounts in millions using
   ROUND(x / 1000000.0, 2) and name the column with an _mn suffix.
   Any column whose alias ends in _mn MUST be divided by 1000000.0.
   For questions about the size of a book or exposure over time, use provisioning.ead_amount
   (it is recorded per reporting date) rather than loan_master balances.
7. When a question asks for a list of items AND an overall total or percentage, compute the
   overall figure across the whole set (for example in a separate WITH clause, or with
   SUM(x) OVER ()). Never GROUP BY the item identifiers when computing an overall figure.
8. Use clear column aliases. Add ORDER BY wherever the question implies a ranking or sort order.
9. Return only the SQL. No explanation, no comments, no markdown fences.

### DATABASE SCHEMA
{schema_context}

### USER QUESTION
{user_question}

### SQL
"""
    return _clean_sql(llm.invoke(generation_prompt).content)


# ---------------------------------------------------------------------------
# Tool 3: Query validation (five checks)
# ---------------------------------------------------------------------------
def validate_query(user_question, candidate_sql, db_connection, query_library, query_id=None):
    """Validate candidate SQL before execution. Returns passed / failed_check / details."""

    result = {"passed": False, "failed_check": None, "details": "", "relevance_confidence": None}

    # Remove comments and string literals so keywords hidden inside them are not misread
    no_comments = re.sub(r"--[^\n]*|/\*.*?\*/", " ", candidate_sql, flags=re.DOTALL)
    no_literals = re.sub(r"'(?:[^']|'')*'", "''", no_comments)

    # Check 1: read-only shape
    sql_upper = no_literals.upper().strip()
    forbidden_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE",
                          "REPLACE", "ATTACH", "DETACH", "CREATE", "PRAGMA", "VACUUM"]
    if not (sql_upper.startswith("SELECT") or sql_upper.startswith("WITH")):
        result["failed_check"] = "read_only_shape"
        result["details"] = "Query must start with SELECT or WITH"
        return result
    for kw in forbidden_keywords:
        if re.search(r"\b" + kw + r"\b", sql_upper):
            result["failed_check"] = "read_only_shape"
            result["details"] = f"Forbidden keyword detected: {kw}"
            return result
    if ";" in no_literals.strip().rstrip(";"):
        result["failed_check"] = "read_only_shape"
        result["details"] = "Multiple statements are not allowed"
        return result

    # Check 2: schema conformance
    cur = db_connection.cursor()
    real_tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    real_columns = set()
    for t in real_tables:
        for col_info in cur.execute(f"PRAGMA table_info({t})").fetchall():
            real_columns.add(col_info[1].lower())
    real_tables_l = {t.lower() for t in real_tables}

    sql_l = no_literals.lower()
    sql_keywords = {
        "select", "from", "where", "and", "or", "group", "by", "order", "having", "limit", "offset", "join",
        "on", "as", "case", "when", "then", "else", "end", "sum", "count", "avg", "min", "max", "round",
        "desc", "asc", "left", "right", "inner", "outer", "cross", "distinct", "null", "is", "not", "in",
        "like", "with", "union", "all", "between", "coalesce", "cast", "real", "integer", "text", "abs",
        "length", "substr", "strftime", "date", "julianday", "ifnull", "nullif", "over", "partition",
        "row_number", "rank", "lag", "lead", "exists", "using", "natural", "true", "false", "upper",
        "lower", "trim", "iif", "total", "group_concat", "except", "intersect", "recursive"}

    # Names the query defines itself: aliases after AS, CTE names, and table aliases
    cte_names = set(re.findall(r"\b([a-z_][a-z0-9_]*)\s+as\s*\(", sql_l))
    defined_names = set(re.findall(r"\bas\s+([a-z_][a-z0-9_]*)", sql_l)) | cte_names
    known_sources = real_tables_l | cte_names
    for m in re.finditer(r"(?=\b([a-z_][a-z0-9_]*)\s+(?:as\s+)?([a-z_][a-z0-9_]*)\b)", sql_l):
        if m.group(1) in known_sources and m.group(2) not in sql_keywords:
            defined_names.add(m.group(2))

    for m in re.finditer(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", sql_l):
        if m.group(1) not in known_sources:
            result["failed_check"] = "schema_conformance"
            result["details"] = f"Unknown table referenced: {m.group(1)}"
            return result
    for m in re.finditer(r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)", sql_l):
        if m.group(1) in cte_names:
            continue
        if m.group(2) not in real_columns and m.group(2) not in defined_names:
            result["failed_check"] = "schema_conformance"
            result["details"] = f"Unknown column referenced: {m.group(0)}"
            return result
    unknown = [tok for tok in set(re.findall(r"\b[a-z_][a-z0-9_]*\b", sql_l))
               if tok not in sql_keywords and tok not in real_columns and tok not in real_tables_l
               and tok not in defined_names and not tok.isdigit()]
    if unknown:
        result["failed_check"] = "schema_conformance"
        result["details"] = f"Unknown identifier(s) not in schema: {sorted(unknown)}"
        return result

    # Check 3: parse-and-plan dry run
    try:
        cur.execute(f"EXPLAIN {candidate_sql}")
        cur.fetchall()
    except sqlite3.Error as e:
        result["failed_check"] = "parse_plan_dry_run"
        result["details"] = f"SQL failed to parse or plan: {str(e)}"
        return result

    # Check 4: LLM relevance check (independent evaluator model)
    is_verified_track = query_id is not None and query_id in query_library
    track_context = (
        "This SQL is a pre-approved VERIFIED TEMPLATE. It is intentionally broad "
        "(e.g., it may return all sectors/categories/stages rather than filtering to "
        "just what the user asked). A separate response-generation step will filter and "
        "highlight the relevant rows afterward. Do NOT fail this query for lacking a "
        "WHERE clause that narrows to the user's specific sector/category/stage; judge "
        "only whether the underlying metric, tables, and aggregation logic match the "
        "question's intent."
        if is_verified_track else
        "This SQL was freshly generated for this specific question and should be "
        "appropriately scoped/filtered to answer it directly."
    )

    relevance_prompt = f"""
You are an independent SQL reviewer at a bank's credit-risk analytics team.
Decide whether the SQL below correctly answers the user's question.

### WHAT TO CHECK
1. Right tables and joins for the data the question asks about.
2. Right metric (e.g., total_outstanding vs. ead_amount vs. ecl_amount) and right aggregation (SUM, AVG, COUNT).
3. Right filters: NPA means asset_classification IN ('Substandard', 'Doubtful', 'Loss');
   impaired means IFRS 9 Stage 3; "latest" means 2025-09-30 for both reporting_date and rating_date.
4. Right grouping, sorting, and time dimension (e.g., all four quarters for a trend question).
5. Amounts shown in millions when the column name ends in _mn.
6. Overall totals or percentages must be calculated across the whole result set, not separately
   for each row (watch for GROUP BY on item identifiers).

### QUERY TYPE
{track_context}

### USER QUESTION
{user_question}

### CANDIDATE SQL
{candidate_sql}

### OUTPUT
Return ONLY a JSON dictionary:
{{
  "verdict": "yes" or "no",
  "confidence": 0.0 to 1.0,
  "reason": "one short sentence"
}}
"""
    relevance_response = evaluator_llm.invoke(relevance_prompt).content.strip()
    json_match = re.search(r"\{.*\}", relevance_response, re.DOTALL)
    try:
        relevance_json = json.loads(json_match.group()) if json_match else None
    except json.JSONDecodeError:
        relevance_json = None
    if relevance_json is None:   # fail closed: an unreadable review does not count as a pass
        result["failed_check"] = "llm_relevance"
        result["details"] = "Relevance check could not be parsed; treating as failed"
        return result
    result["relevance_confidence"] = relevance_json.get("confidence", 0.0)
    if relevance_json.get("verdict") == "no" or result["relevance_confidence"] < 0.6:
        result["failed_check"] = "llm_relevance"
        result["details"] = f"Relevance check failed: {relevance_json.get('reason', 'unknown')}"
        return result

    # Check 5: verified template integrity (output columns must match the approved template)
    if is_verified_track:
        def clean(s):
            return s.strip().rstrip(";")
        try:
            expected_cols = [d[0].lower() for d in cur.execute(
                f"SELECT * FROM ({clean(query_library[query_id]['sql'])}) LIMIT 0").description]
            actual_cols = [d[0].lower() for d in cur.execute(
                f"SELECT * FROM ({clean(candidate_sql)}) LIMIT 0").description]
            if expected_cols != actual_cols:
                result["failed_check"] = "template_integrity"
                result["details"] = f"Expected columns {expected_cols}, got {actual_cols}"
                return result
        except sqlite3.Error as e:
            result["failed_check"] = "template_integrity"
            result["details"] = f"Template integrity check failed: {str(e)}"
            return result

    result["passed"] = True
    result["details"] = "All validation checks passed"
    return result


# ---------------------------------------------------------------------------
# Tool 4: Retry generation
# ---------------------------------------------------------------------------
def retry_generation(user_question, failed_sql, error_message, schema_context):
    """Regenerate SQL once after a validation failure, feeding the error back to the LLM."""

    retry_prompt = f"""
You are a senior credit-risk data analyst fixing a SQL query for a commercial lending
portfolio stored in SQLite. The query below failed an automated validation check.
Write ONE corrected query that answers the original question.

### HOW TO FIX IT
1. Read the validation error and correct exactly what it describes. Keep everything else
   that was correct.
2. Preserve the original intent of the user's question. Do not change what is being asked.
3. If the error is a relevance failure (wrong metric, filter, grouping or time period),
   rethink the logic rather than only fixing syntax.
4. If the error is a schema failure, use only the tables and columns listed in the schema
   below. Never invent a name.
5. If the error is a parse or planning failure, correct the SQLite syntax.

### RULES (same as the original generation)
- Output a single read-only SELECT statement (WITH ... SELECT is allowed). Never use
  INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, ATTACH, or multiple statements.
- Use SQLite syntax only.
- NPA means asset_classification IN ('Substandard', 'Doubtful', 'Loss').
  "Impaired" means IFRS 9 Stage 3 (provisioning.ifrs9_stage = 3).
- "Latest" means reporting_date = '2025-09-30' (provisioning) or rating_date = '2025-09-30' (borrower_rating).
- Any column whose alias ends in _mn must be divided by 1000000.0, and rounded: ROUND(x / 1000000.0, 2).
- When a question asks for a list of items AND an overall total or percentage, compute the
  overall figure across the whole set (separate WITH clause or SUM(x) OVER ()). Never GROUP BY
  the item identifiers when computing an overall figure.
- Return only the corrected SQL. No explanation, no comments, no markdown fences.

User Question:
{user_question}

Failed SQL:
{failed_sql}

Validation Error:
{error_message}

Database Schema:
{schema_context}

Corrected SQL:
"""
    return _clean_sql(llm.invoke(retry_prompt).content)


# ---------------------------------------------------------------------------
# Tool 5: Query execution
# ---------------------------------------------------------------------------
def execute_query(validated_sql, db_connection):
    """Execute gate-passed SQL on the read-only connection and sanity-check the result."""

    result = {"dataframe": None, "reasonable": True, "warnings": []}

    try:
        df = pd.read_sql_query(validated_sql, db_connection)
    except Exception as e:
        result["dataframe"] = pd.DataFrame()
        result["reasonable"] = False
        result["warnings"].append(f"Execution error: {e}")
        return result
    result["dataframe"] = df

    if df.empty:
        result["warnings"].append("Query returned an empty result")

    for col in df.select_dtypes(include="number").columns:
        if (df[col] < 0).any() and "deviation" not in col.lower() and "change" not in col.lower():
            result["warnings"].append(f"Column {col} contains negative values")
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result["warnings"].append(f"Column {col} has {null_count} null values")

    if len(result["warnings"]) > 2:
        result["reasonable"] = False

    return result


# ---------------------------------------------------------------------------
# Tool 6: Response generation
# ---------------------------------------------------------------------------
def generate_response(user_question, dataframe, route, query_id=None, executed_sql=None):
    """Write a short, focused answer from the query result."""

    if route == "verified":
        scope_note = (
            "The data comes from a broad pre-approved report that may contain more rows or columns "
            "than the user asked about. Use only the rows and columns that answer the question. "
            "Ignore the rest, and do not summarize the whole table."
        )
    else:
        scope_note = (
            "The data comes from a query written specifically for this question. "
            "Report what it shows."
        )

    # Pre-compute ratios and flag counts in Python so the LLM never does arithmetic
    ratio_notes = []
    cols = list(dataframe.columns)
    tot = next((c for c in cols if c.lower().startswith("total_outstanding")), None)
    npa = next((c for c in cols if "npa" in c.lower()), None)
    lab = next((c for c in cols if not pd.api.types.is_numeric_dtype(dataframe[c])), None)
    if tot and npa:
        for _, r in dataframe.iterrows():
            if r[tot]:
                name = r[lab] if lab else "Overall"
                ratio_notes.append(f"{name}: NPA ratio = {round(r[npa] / r[tot] * 100, 2)}%")
    ratio_block = "\n".join(ratio_notes) if ratio_notes else "None"

    flag_notes = []
    for c in cols:
        if c.lower().startswith("is_") and set(dataframe[c].dropna().unique()) <= {0, 1}:
            n1 = int(dataframe[c].sum())
            n = len(dataframe)
            flag_notes.append(f"{c}: {n1} of {n} rows flagged = 1 ({round(n1 / n * 100, 2)}%)")
    if flag_notes:
        ratio_block = (ratio_block + "\n" if ratio_block != "None" else "") + "\n".join(flag_notes)

    shown = dataframe.head(60)
    shown_note = f" (first 60 of {len(dataframe)} shown)" if len(dataframe) > 60 else ""

    response_prompt = f"""
You are a credit-risk analyst at a bank briefing a senior risk manager. Answer the user's
question using ONLY the query result below.

### RULES
1. Answer exactly what was asked. Open with the direct answer in the first sentence.
2. Use exact figures from the data. Never estimate, round differently, or invent a number.
   Amounts in columns ending in _mn are in millions of USD. Write them like "$1,195.12M".
3. Pre-computed ratios and counts are listed below. Use them exactly as given. Never count
   rows or calculate percentages yourself. If a percentage column in the data disagrees with
   a pre-computed figure, use the pre-computed figure.
4. {scope_note}
5. If the question is about overdue, delinquent or past-due loans, the "Current" or "0 days"
   group is NOT overdue. Leave it out of the answer, and focus on the buckets that are
   actually past due.
6. For a trend over time, give the first value, the last value, and say where the largest
   change happened.
7. If the result is a long list, do not read it out. Give the count, the totals or the top
   few entries, and the one or two most important patterns.
8. Add one short sentence of context only if it is directly supported by figures in the data
   (for example, a rank among the rows or a change over time). Do not comment on overall
   portfolio risk, do not give recommendations, and do not speculate.
9. If the data is empty or does not contain what was asked, say so plainly.
10. Keep it to 3-4 sentences of plain prose. No tables, no bullet points, no headers.

### PRE-COMPUTED RATIOS AND COUNTS
{ratio_block}

### SQL THAT PRODUCED THIS RESULT
{executed_sql}
Filters in the SQL (for example a WHERE clause on one sector) are already applied to the
result. If the SQL filters to a subject named in the question, the figures belong to that
subject. Never say the data does not specify something the SQL filter already answers.

### USER QUESTION
{user_question}

### QUERY RESULT ({len(dataframe)} rows{shown_note})
{shown.to_string(index=False)}

### ANSWER
"""
    return llm.invoke(response_prompt).content.strip()


# ---------------------------------------------------------------------------
# Pipeline: classify -> build SQL -> validate -> (retry once) -> execute -> respond
# ---------------------------------------------------------------------------
def run_pipeline(user_question, db_connection, query_library=None, schema_context=None):
    """Run the full query engine for one question and return the log plus the result data."""

    query_library = query_library or VERIFIED_QUERY_LIBRARY
    schema_context = schema_context or DATABASE_SCHEMA

    log = {
        "user_question": user_question,
        "route": None,
        "query_id": None,
        "match_reason": None,
        "candidate_sql": None,
        "gate_result": None,
        "retry_used": False,
        "escalated": False,
        "executed_sql": None,
        "row_count": None,
        "warnings": [],
        "confidence": None,
        "narrative": None,
    }

    # Step 1: intent classification
    classification = classify_intent(user_question, query_library)
    log["route"] = classification["route"]
    log["query_id"] = classification.get("query_id")
    log["match_reason"] = classification.get("match_reason")

    # Step 2: query construction
    if log["route"] == "verified" and log["query_id"] in query_library:
        candidate_sql = query_library[log["query_id"]]["sql"]
    else:
        candidate_sql = generate_query(user_question, schema_context)
    log["candidate_sql"] = candidate_sql

    # Step 3: validation gate
    gate = validate_query(user_question, candidate_sql, db_connection, query_library, log["query_id"])
    log["gate_result"] = gate

    # Step 4: one retry on the generated track
    if not gate["passed"] and log["route"] == "generated":
        candidate_sql = retry_generation(user_question, candidate_sql, gate["details"], schema_context)
        log["candidate_sql"] = candidate_sql
        log["retry_used"] = True
        gate = validate_query(user_question, candidate_sql, db_connection, query_library, None)
        log["gate_result"] = gate

    # Step 5: escalate if still failing
    if not gate["passed"]:
        log["escalated"] = True
        log["narrative"] = ("Query could not be reliably resolved. Escalated to a human analyst. "
                            f"Failure: {gate['details']}")
        log["confidence"] = "ESCALATED"
        return {"log": log, "dataframe": None, **log}

    # Step 6: execute
    log["executed_sql"] = candidate_sql
    exec_result = execute_query(candidate_sql, db_connection)
    df = exec_result["dataframe"]
    log["row_count"] = len(df)
    log["warnings"] = exec_result["warnings"]

    # Step 7: response generation
    log["narrative"] = generate_response(user_question, df, log["route"], log["query_id"],
                                         executed_sql=candidate_sql)
    log["confidence"] = gate.get("relevance_confidence")

    return {"log": log, "dataframe": df, **log}
