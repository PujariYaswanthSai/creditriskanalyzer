"""Convert natural language questions into SQL queries."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List

import pandas as pd
import google.generativeai as genai

from src.talk_to_data.prompt_templates import SCHEMA_COLUMNS, SYSTEM_PROMPT
from src.talk_to_data.query_runner import QueryRunner
from src.utils.logger import get_logger


SQL_KEYWORDS = {
	"SELECT",
	"FROM",
	"WHERE",
	"GROUP",
	"BY",
	"ORDER",
	"LIMIT",
	"HAVING",
	"JOIN",
	"LEFT",
	"RIGHT",
	"INNER",
	"OUTER",
	"ON",
	"AS",
	"AND",
	"OR",
	"NOT",
	"IN",
	"IS",
	"NULL",
	"BETWEEN",
	"LIKE",
	"DISTINCT",
	"DESC",
	"ASC",
	"CASE",
	"WHEN",
	"THEN",
	"ELSE",
	"END",
	"WITH",
	"UNION",
	"ALL",
	"COUNT",
	"AVG",
	"SUM",
	"MIN",
	"MAX",
	"ROUND",
	"CAST",
	"COALESCE",
	"ABS",
	"UPPER",
	"LOWER",
	"LENGTH",
	"TRIM",
}


@dataclass
class TalkToDataResult:
	sql_query: str
	result_df: pd.DataFrame
	business_summary: str


class TalkToData:
	"""Use Gemini to translate questions into SQL and summarize query results."""

	def __init__(self, model: str = "gemini-1.5-flash") -> None:
		self.logger = get_logger(self.__class__.__name__)
		api_key = os.getenv("gemini_API_KEY")
		if not api_key:
			raise ValueError("gemini_API_KEY is not set in the .env file")

		genai.configure(api_key=api_key)
		self.model_name = model
		self.prompt = SYSTEM_PROMPT
		self.query_runner = QueryRunner()

	@staticmethod
	def _strip_code_fences(text: str) -> str:
		cleaned = text.strip()
		cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
		cleaned = re.sub(r"\s*```$", "", cleaned)
		return cleaned.strip()

	@staticmethod
	def _extract_sql(text: str) -> str:
		cleaned = TalkToData._strip_code_fences(text)
		match = re.search(r"(WITH|SELECT)\b[\s\S]*", cleaned, flags=re.IGNORECASE)
		if not match:
			raise ValueError("Claude did not return a SQL statement")
		sql = match.group(0).strip()
		if sql.endswith(";"):
			sql = sql[:-1].strip()
		return sql

	def _normalize_sql(self, sql: str) -> str:
		normalized = self._strip_code_fences(sql)
		normalized = normalized.strip()
		if normalized.endswith(";"):
			normalized = normalized[:-1].strip()
		return normalized

	def _validate_sql(self, sql: str) -> None:
		normalized = self._normalize_sql(sql)
		if not re.match(r"^(WITH|SELECT)\b", normalized, flags=re.IGNORECASE):
			raise ValueError("Only SELECT or WITH queries are allowed")

		if ";" in normalized:
			raise ValueError("Multiple SQL statements are not allowed")

		stripped = re.sub(r"'([^']|'')*'", "", normalized)
		cte_names = set(
			re.findall(
				r"(?:\bWITH\b|,)\s*([A-Za-z_][A-Za-z0-9_]*)\s+AS\s*\(",
				stripped,
				flags=re.IGNORECASE,
			)
		)
		table_aliases = set(
			re.findall(
				r"\b(?:FROM|JOIN)\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?(?:applicants|[A-Za-z_][A-Za-z0-9_]*)\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*)",
				stripped,
				flags=re.IGNORECASE,
			)
		)
		aliases = set(re.findall(r"\bAS\s+([A-Za-z_][A-Za-z0-9_]*)", stripped, flags=re.IGNORECASE))
		tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", stripped))
		allowed = set(SCHEMA_COLUMNS) | SQL_KEYWORDS | aliases | cte_names | table_aliases | {"applicants"}

		unknown_tokens = {
			token
			for token in tokens
			if token.upper() not in SQL_KEYWORDS
			and token not in allowed
			and token.upper() not in {column.upper() for column in SCHEMA_COLUMNS}
		}

		if unknown_tokens:
			raise ValueError(
				"SQL references column or identifier(s) not present in schema: "
				+ ", ".join(sorted(unknown_tokens))
			)

		try:
			self.query_runner.run(f"EXPLAIN QUERY PLAN {normalized}")
		except Exception as exc:
			raise ValueError(f"SQL failed validation: {exc}") from exc

	def _call_llm(self, messages: List[Dict[str, str]], max_tokens: int = 512) -> str:
		model = genai.GenerativeModel(
			model_name=self.model_name,
			system_instruction=self.prompt,
			generation_config=genai.types.GenerationConfig(
				temperature=0.0,
				max_output_tokens=max_tokens,
			)
		)
		
		# Gemini expects parts like {"role": "user", "parts": ["..."]} for history
		# But since we just pass one user message, we can just pass the text.
		prompt_text = next(m["content"] for m in messages if m["role"] == "user")
		response = model.generate_content(prompt_text)
		return response.text.strip()

	def _summarize_result(self, question: str, sql_query: str, result_df: pd.DataFrame) -> str:
		sample_text = result_df.head(20).to_csv(index=False) if not result_df.empty else "<empty result set>"
		messages = [
			{
				"role": "user",
				"content": (
					"Summarize this SQL result in plain English for a business user. "
					"Be concise and avoid jargon.\n\n"
					f"Question: {question}\n"
					f"SQL: {sql_query}\n"
					f"Result preview:\n{sample_text}"
				),
			}
		]
		return self._call_llm(messages, max_tokens=256)

	def ask(self, question: str) -> Dict[str, Any]:
		"""Generate SQL, execute it, and summarize the result."""

		sql_messages = [
			{
				"role": "user",
				"content": question,
			}
		]
		raw_sql = self._call_llm(sql_messages, max_tokens=512)
		sql_query = self._extract_sql(raw_sql)
		self._validate_sql(sql_query)

		result_df = self.query_runner.run(sql_query)
		business_summary = self._summarize_result(question, sql_query, result_df)

		return {
			"sql_query": sql_query,
			"result_df": result_df,
			"business_summary": business_summary,
		}