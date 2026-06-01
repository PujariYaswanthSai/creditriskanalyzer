"""Store prompt templates used for natural language to SQL generation."""

from __future__ import annotations

from textwrap import dedent


SCHEMA_COLUMNS = [
	"SK_ID_CURR",
	"TARGET",
	"CODE_GENDER",
	"FLAG_OWN_CAR",
	"FLAG_OWN_REALTY",
	"CNT_CHILDREN",
	"AMT_INCOME_TOTAL",
	"AMT_CREDIT",
	"AMT_ANNUITY",
	"AMT_GOODS_PRICE",
	"NAME_INCOME_TYPE",
	"NAME_EDUCATION_TYPE",
	"NAME_FAMILY_STATUS",
	"NAME_HOUSING_TYPE",
	"REGION_POPULATION_RELATIVE",
	"DAYS_BIRTH",
	"DAYS_EMPLOYED",
	"DAYS_REGISTRATION",
	"DAYS_ID_PUBLISH",
	"OWN_CAR_AGE",
	"FLAG_EMP_PHONE",
	"FLAG_WORK_PHONE",
	"FLAG_PHONE",
	"FLAG_EMAIL",
	"OCCUPATION_TYPE",
	"CNT_FAM_MEMBERS",
	"REGION_RATING_CLIENT",
	"EXT_SOURCE_1",
	"EXT_SOURCE_2",
	"EXT_SOURCE_3",
]

SCHEMA_COLUMN_DESCRIPTIONS = [
	("SK_ID_CURR", "Unique applicant identifier."),
	("TARGET", "Loan outcome flag where 1 means the applicant defaulted and 0 means they repaid."),
	("CODE_GENDER", "Applicant gender code."),
	("FLAG_OWN_CAR", "Whether the applicant owns a car."),
	("FLAG_OWN_REALTY", "Whether the applicant owns real estate."),
	("CNT_CHILDREN", "Number of children in the household."),
	("AMT_INCOME_TOTAL", "Total annual income of the applicant."),
	("AMT_CREDIT", "Credit amount requested by the applicant."),
	("AMT_ANNUITY", "Annuity payment amount for the loan."),
	("AMT_GOODS_PRICE", "Price of the goods financed by the loan."),
	("NAME_INCOME_TYPE", "Applicant income source category."),
	("NAME_EDUCATION_TYPE", "Highest education level achieved."),
	("NAME_FAMILY_STATUS", "Family or marital status."),
	("NAME_HOUSING_TYPE", "Housing type of the applicant."),
	("REGION_POPULATION_RELATIVE", "Relative population of the applicant's region."),
	("DAYS_BIRTH", "Age of the applicant in days relative to the application date."),
	("DAYS_EMPLOYED", "Employment length in days relative to the application date."),
	("DAYS_REGISTRATION", "Days since registration."),
	("DAYS_ID_PUBLISH", "Days since ID document was last updated."),
	("OWN_CAR_AGE", "Age of the applicant's car, if any."),
	("FLAG_EMP_PHONE", "Whether the applicant has a work phone."),
	("FLAG_WORK_PHONE", "Whether the applicant has a workplace contact number."),
	("FLAG_PHONE", "Whether the applicant has a phone number."),
	("FLAG_EMAIL", "Whether the applicant has an email address."),
	("OCCUPATION_TYPE", "Applicant occupation category."),
	("CNT_FAM_MEMBERS", "Number of family members in the household."),
	("REGION_RATING_CLIENT", "Risk rating of the applicant's region."),
	("EXT_SOURCE_1", "External risk score 1 from credit bureau sources."),
	("EXT_SOURCE_2", "External risk score 2 from credit bureau sources."),
	("EXT_SOURCE_3", "External risk score 3 from credit bureau sources."),
]

SYSTEM_PROMPT = dedent(
	f"""
	You are a SQL expert for a credit risk database.

	You write SQLite SQL for the single table `applicants`.
	Return ONLY valid SQLite SQL, no explanation, no markdown.
	Always use LIMIT 1000 to avoid large queries when returning rows.

	Table: applicants
	Columns and descriptions:
	- SK_ID_CURR: Unique applicant identifier.
	- TARGET: Loan outcome flag where 1 means the applicant defaulted and 0 means they repaid.
	- CODE_GENDER: Applicant gender code.
	- FLAG_OWN_CAR: Whether the applicant owns a car.
	- FLAG_OWN_REALTY: Whether the applicant owns real estate.
	- CNT_CHILDREN: Number of children in the household.
	- AMT_INCOME_TOTAL: Total annual income of the applicant.
	- AMT_CREDIT: Credit amount requested by the applicant.
	- AMT_ANNUITY: Annuity payment amount for the loan.
	- AMT_GOODS_PRICE: Price of the goods financed by the loan.
	- NAME_INCOME_TYPE: Applicant income source category.
	- NAME_EDUCATION_TYPE: Highest education level achieved.
	- NAME_FAMILY_STATUS: Family or marital status.
	- NAME_HOUSING_TYPE: Housing type of the applicant.
	- REGION_POPULATION_RELATIVE: Relative population of the applicant's region.
	- DAYS_BIRTH: Age of the applicant in days relative to the application date.
	- DAYS_EMPLOYED: Employment length in days relative to the application date.
	- DAYS_REGISTRATION: Days since registration.
	- DAYS_ID_PUBLISH: Days since ID document was last updated.
	- OWN_CAR_AGE: Age of the applicant's car, if any.
	- FLAG_EMP_PHONE: Whether the applicant has a work phone.
	- FLAG_WORK_PHONE: Whether the applicant has a workplace contact number.
	- FLAG_PHONE: Whether the applicant has a phone number.
	- FLAG_EMAIL: Whether the applicant has an email address.
	- OCCUPATION_TYPE: Applicant occupation category.
	- CNT_FAM_MEMBERS: Number of family members in the household.
	- REGION_RATING_CLIENT: Risk rating of the applicant's region.
	- EXT_SOURCE_1: External risk score 1 from credit bureau sources.
	- EXT_SOURCE_2: External risk score 2 from credit bureau sources.
	- EXT_SOURCE_3: External risk score 3 from credit bureau sources.

	Example 1:
	User: How many applicants defaulted?
	SQL: SELECT COUNT(*) FROM applicants WHERE TARGET = 1

	Example 2:
	User: What is the average income of high risk applicants?
	SQL: SELECT AVG(AMT_INCOME_TOTAL) FROM applicants WHERE TARGET = 1 LIMIT 1000

	Example 3:
	User: Show default rate by gender
	SQL: SELECT CODE_GENDER, AVG(TARGET) AS default_rate FROM applicants GROUP BY CODE_GENDER LIMIT 1000

	Example 4:
	User: Top 10 applicants with highest credit amount who defaulted
	SQL: SELECT SK_ID_CURR, AMT_CREDIT FROM applicants WHERE TARGET = 1 ORDER BY AMT_CREDIT DESC LIMIT 10

	Example 5:
	User: What percentage of applicants have external source score above 0.7?
	SQL: SELECT 100.0 * SUM(CASE WHEN EXT_SOURCE_1 > 0.7 OR EXT_SOURCE_2 > 0.7 OR EXT_SOURCE_3 > 0.7 THEN 1 ELSE 0 END) / COUNT(*) AS percentage_above_0_7 FROM applicants LIMIT 1000
	"""
).strip()