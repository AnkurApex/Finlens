# -*- coding: utf-8 -*-
"""
FinLens — scripts/download_sec_filing.py

Downloads a 10-K or 10-Q filing from SEC EDGAR into data/filings/.

Uses the public EDGAR REST API (no API key needed).
SEC requires a User-Agent header — identify your tool/email as below.

Usage examples:
    python scripts/download_sec_filing.py --ticker AAPL
    python scripts/download_sec_filing.py --ticker MSFT --form 10-K
    python scripts/download_sec_filing.py --ticker GOOGL --out-dir data/filings

Output:
    data/filings/{TICKER}_{FORM}_{YEAR}{.pdf|.htm}

The script prefers a PDF document over HTML if the filing index contains one.
PyMuPDF (fitz.open) handles both formats, so ingestion works either way.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import io
import sys

import requests

# Force UTF-8 on Windows to avoid charmap errors with any non-ASCII output
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── SEC EDGAR API constants ──────────────────────────────────────────────────
# SEC requires a descriptive User-Agent. Change if you use this commercially.
_HEADERS = {
    "User-Agent": "FinLens-Smoke-Test dev@finlens.local",
    "Accept-Encoding": "gzip, deflate",
    "Accept": "application/json, */*",
}
_SEC_BASE = "https://www.sec.gov"
_DATA_BASE = "https://data.sec.gov"

# Polite delay between requests to stay well under the 10 req/s SEC limit
_REQUEST_DELAY_S = 0.15


def _get(url: str, stream: bool = False, timeout: int = 30) -> requests.Response:
    """GET wrapper with polite delay and error handling."""
    time.sleep(_REQUEST_DELAY_S)
    resp = requests.get(url, headers=_HEADERS, timeout=timeout, stream=stream)
    resp.raise_for_status()
    return resp


# ── CIK lookup ────────────────────────────────────────────────────────────────

def _lookup_cik(ticker: str) -> tuple[str, str, str]:
    """Return (raw_cik, padded_cik_10, company_name) for a ticker symbol.

    Uses SEC's company_tickers.json — updated daily by the SEC.
    """
    print(f"  Looking up CIK for ticker '{ticker}' …")
    url = f"{_SEC_BASE}/files/company_tickers.json"
    data = _get(url).json()

    ticker_upper = ticker.upper()
    for entry in data.values():
        if entry["ticker"].upper() == ticker_upper:
            raw_cik = str(entry["cik_str"])
            padded = raw_cik.zfill(10)
            return raw_cik, padded, entry["title"]

    raise ValueError(
        f"Ticker '{ticker}' not found in SEC EDGAR. "
        "Verify the ticker symbol at https://www.sec.gov/cgi-bin/browse-edgar"
    )


# ── Filing lookup ─────────────────────────────────────────────────────────────

def _get_latest_filing(padded_cik: str, form_type: str) -> dict:
    """Return metadata dict for the most recent filing of the given form type."""
    url = f"{_DATA_BASE}/submissions/CIK{padded_cik}.json"
    print(f"  Fetching submissions for CIK {padded_cik} …")
    submissions = _get(url).json()

    recent = submissions["filings"]["recent"]
    forms = recent["form"]

    for i, form in enumerate(forms):
        if form == form_type:
            return {
                "accession_number": recent["accessionNumber"][i],
                "filing_date":      recent["filingDate"][i],
                "primary_document": recent["primaryDocument"][i],
                "form":             form,
            }

    # If not in recent, check older filing pages (pagination)
    for page_ref in submissions["filings"].get("files", []):
        page_url = f"{_DATA_BASE}/submissions/{page_ref['name']}"
        page_data = _get(page_url).json()
        for i, form in enumerate(page_data["form"]):
            if form == form_type:
                return {
                    "accession_number": page_data["accessionNumber"][i],
                    "filing_date":      page_data["filingDate"][i],
                    "primary_document": page_data["primaryDocument"][i],
                    "form":             form,
                }

    raise ValueError(
        f"No {form_type} filing found for CIK {padded_cik}. "
        "Try a different form type (10-K, 10-Q)."
    )


def _get_filing_index(raw_cik: str, accession_number: str) -> list[dict]:
    """Return list of {name, type, size} dicts from the filing index JSON."""
    accession_clean = accession_number.replace("-", "")
    url = (
        f"{_SEC_BASE}/Archives/edgar/data/{raw_cik}/"
        f"{accession_clean}/{accession_number}-index.json"
    )
    try:
        data = _get(url).json()
        return data.get("directory", {}).get("item", [])
    except Exception:
        return []  # index JSON not always available; fall back to primary doc


# ── Document selection ────────────────────────────────────────────────────────

def _pick_document(
    raw_cik: str,
    accession_number: str,
    primary_document: str,
    index_items: list[dict],
) -> tuple[str, str]:
    """Return (document_url, chosen_filename).

    Strategy:
      1. Scan the filing index for a PDF with 'annual' or '10-k' in its name.
      2. Fall back to the primary document (usually .htm).
    """
    accession_clean = accession_number.replace("-", "")
    base = f"{_SEC_BASE}/Archives/edgar/data/{raw_cik}/{accession_clean}"

    # Try to find a PDF in the filing package
    pdf_candidates = [
        item["name"]
        for item in index_items
        if item.get("name", "").lower().endswith(".pdf")
    ]
    if pdf_candidates:
        # Prefer a PDF whose name looks like the main report
        best = next(
            (n for n in pdf_candidates if any(k in n.lower() for k in ("10k", "10-k", "annual"))),
            pdf_candidates[0],
        )
        return f"{base}/{best}", best

    # Fall back to primary document (HTML is fine — fitz handles both)
    return f"{base}/{primary_document}", primary_document


# ── Download ──────────────────────────────────────────────────────────────────

def download(
    ticker: str,
    form_type: str = "10-K",
    out_dir: Path = Path("data/filings"),
) -> Path:
    """Full download flow. Returns path to the saved file."""
    print(f"\n── SEC EDGAR Downloader — {ticker} {form_type} ──────────────────")

    out_dir.mkdir(parents=True, exist_ok=True)

    raw_cik, padded_cik, company_name = _lookup_cik(ticker)
    print(f"  Company: {company_name}  CIK: {raw_cik}")

    filing_meta = _get_latest_filing(padded_cik, form_type)
    year = filing_meta["filing_date"][:4]
    accession = filing_meta["accession_number"]
    print(
        f"  Filing:  {filing_meta['form']} filed {filing_meta['filing_date']} "
        f"(accession {accession})"
    )

    index_items = _get_filing_index(raw_cik, accession)
    doc_url, doc_filename = _pick_document(
        raw_cik, accession, filing_meta["primary_document"], index_items
    )

    ext = Path(doc_filename).suffix.lower()
    out_filename = f"{ticker.upper()}_{form_type.replace('-', '')}_{year}{ext}"
    out_path = out_dir / out_filename

    if out_path.exists():
        print(f"  Already downloaded: {out_path}  (skipping)")
        _print_filing_id(ticker, form_type, year)
        return out_path

    print(f"  Downloading: {doc_url}")
    print(f"  Saving to:   {out_path}")
    resp = _get(doc_url, stream=True, timeout=120)

    total = int(resp.headers.get("Content-Length", 0))
    downloaded = 0
    with open(out_path, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=65_536):
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r  Progress: {downloaded:,} / {total:,} bytes ({pct:.0f}%)  ", end="")
    print()

    file_size_mb = out_path.stat().st_size / 1_048_576
    print(f"  Saved: {out_path}  ({file_size_mb:.1f} MB)")

    _print_filing_id(ticker, form_type, year)
    return out_path


def _print_filing_id(ticker: str, form_type: str, year: str) -> None:
    filing_id = f"{ticker.upper()}_{form_type.replace('-', '')}_{year}"
    print(f"\n  [OK] filing_id to use with ingest_filing.py:")
    print(f"    {filing_id}")
    print(
        f"\n  Ingest command (from ml-service/ with venv active):\n"
        f"    python -m ingestion.ingest_filing \\\n"
        f"      --pdf ../data/filings/{ticker.upper()}_{form_type.replace('-', '')}_{year}* \\\n"
        f"      --filing-id {filing_id} \\\n"
        f"      --company \"<company name>\"\n"
    )


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a 10-K or 10-Q filing from SEC EDGAR.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL, MSFT, GOOGL")
    parser.add_argument("--form", default="10-K", help="Filing form type (default: 10-K)")
    parser.add_argument(
        "--out-dir",
        default="data/filings",
        type=Path,
        help="Output directory (default: data/filings)",
    )
    args = parser.parse_args()

    try:
        download(ticker=args.ticker, form_type=args.form, out_dir=args.out_dir)
    except ValueError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except requests.HTTPError as exc:
        print(f"\n[ERROR] HTTP {exc.response.status_code}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
