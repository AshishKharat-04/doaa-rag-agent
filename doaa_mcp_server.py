# MCP Server for IIT Kanpur DOAA Academic Assistant

from mcp.server.fastmcp import FastMCP
from pathlib import Path
import re

mcp = FastMCP("IITK-DOAA-Assistant")

TEXT = Path(__file__).with_name("doaa_corpus.txt").read_text(encoding="utf-8")
CHUNKS = [TEXT[i:i + 1000] for i in range(0, len(TEXT), 800)]  # 1000-char chunks, 200 overlap (same as notebook)

def keyword_search(query, k=3):
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 3]
    scored = sorted(((sum(c.lower().count(w) for w in words), c) for c in CHUNKS), key=lambda x: -x[0])
    return [c for s, c in scored[:k] if s > 0]

@mcp.tool()
def search_doaa(query: str) -> str:
    """Searches IIT Kanpur DOAA website data for academic rules, procedures and notices."""
    hits = keyword_search(query)
    return "\n\n".join(hits) if hits else "No relevant information found."

@mcp.tool()
def calculate_spi(grades: str) -> str:
    """Calculates SPI for IIT Kanpur students. Input: comma-separated 'credits:gradepoint' pairs, e.g. '4:9,3:8,4:10'."""
    try:
        pairs = [tuple(map(float, p.strip().split(':'))) for p in grades.split(',') if p.strip()]
        if not pairs or any(not 0 <= g <= 10 or c <= 0 for c, g in pairs): return "Error: credits must be > 0 and grade points between 0 and 10."
        tc, tp = sum(c for c, _ in pairs), sum(c * g for c, g in pairs)
        return f"SPI = {tp:g}/{tc:g} = {tp / tc:.2f}"
    except Exception: return "Error: invalid input. Use format 'credits:gradepoint', e.g. '4:9,3:8,4:10'."

@mcp.tool()
def check_branch_change(cpi: float) -> str:
    """Returns IIT Kanpur branch change rules from DOAA data together with the student's CPI, to judge eligibility."""
    hits = sorted(CHUNKS, key=lambda c: -c.lower().count("branch change"))[:3]
    return f"Student CPI: {cpi}\nRelevant DOAA branch change rules:\n" + "\n\n".join(hits)

if __name__ == "__main__":
    mcp.run(transport="stdio")
