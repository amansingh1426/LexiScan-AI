import re
from typing import Dict, List


class ClauseRules:
    def analyze_legal_clauses(self, text: str) -> List[Dict]:
        """Analyze and extract key legal clauses"""
        clauses: List[Dict] = []

        # Helper to extract numeric metadata from clause text
        def extract_clause_meta(clause_text: str) -> Dict:
            meta: Dict = {"months": [], "days": [], "percent": [], "amounts": [], "dates": []}

            # months/days
            for m in re.findall(r"(\d+)\s*(?:months|month|mos|m)\b", clause_text, re.IGNORECASE):
                try:
                    meta["months"].append(int(m))
                except (ValueError, OverflowError):
                    pass
            for d in re.findall(r"(\d+)\s*(?:days|day)\b", clause_text, re.IGNORECASE):
                try:
                    meta["days"].append(int(d))
                except (ValueError, OverflowError):
                    pass

            # percentages
            for p in re.findall(r"(\d+(?:\.\d+)?)\s*%", clause_text):
                try:
                    meta["percent"].append(float(p))
                except (ValueError, OverflowError):
                    pass

            # currency amounts (₹, Rs, INR, numeric with commas)
            for amt in re.findall(r"(?:₹|Rs\.?|INR)\s*([\d,]+(?:\.\d+)?)", clause_text, re.IGNORECASE):
                try:
                    cleaned = amt.replace(',', '')
                    meta["amounts"].append(float(cleaned))
                except (ValueError, OverflowError):
                    pass

            # ISO-like dates and simple date phrases (e.g., 1 January 2020)
            for dt in re.findall(r"(\d{1,2}\s+\w+\s+\d{4})", clause_text):
                meta["dates"].append(dt)

            return meta

        # Expanded patterns to capture more clause types
        patterns = {
            "termination": r"terminat[ie].*?(?:\.|;|\n)",
            "termination_for_convenience": r"termination for convenience.*?(?:\.|;|\n)",
            "non_compete": r"non.?compet.*?(?:\.|;|\n)",
            "confidentiality": r"confidential.*?(?:\.|;|\n)",
            "nda": r"non-?disclos.*?(?:\.|;|\n)|\bnda\b.*?(?:\.|;|\n)",
            "payment": r"payment.*?(?:\.|;|\n)",
            "payment_terms": r"payment terms.*?(?:\.|;|\n)",
            "liability": r"liabilit.*?(?:\.|;|\n)",
            "indemnity": r"indemnit.*?(?:\.|;|\n)",
            "notice": r"notice.*?(?:\.|;|\n)",
            "penalty": r"penalt.*?(?:\.|;|\n)",
            "governing_law": r"governing law|jurisdiction|seat of arbitration.*?(?:\.|;|\n)",
            "effective_date": r"effective date.*?(?:\.|;|\n)|effective from.*?(?:\.|;|\n)",
            "security_deposit": r"security deposit.*?(?:\.|;|\n)",
            "probation": r"probation.*?(?:\.|;|\n)",
            "severance": r"severance.*?(?:\.|;|\n)",
            "ip": r"intellectual property|invention|assign.*?ip|ownership of deliverables.*?(?:\.|;|\n)",
            "sla": r"sla|service level|uptime|response time|availability.*?(?:\.|;|\n)",
            "warranty": r"warrant.*?(?:\.|;|\n)",
            "retention": r"retention.*?(?:\.|;|\n)",
            "performance_bond": r"performance bond|bank guarantee.*?(?:\.|;|\n)",
            "assignment": r"assign.*?(?:\.|;|\n)",
            "taxes": r"gst|tax(es)?|tds|withhold.*?(?:\.|;|\n)",
            "stamp_duty": r"stamp duty|registration.*?(?:\.|;|\n)",
            "arbitration": r"arbitrat.*?(?:\.|;|\n)",
        }

        # Search and extract
        for clause_type, pattern in patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
            # Limit number of matches per clause type to avoid large outputs
            for match in matches[:5]:
                clause_text = match.strip()
                meta = extract_clause_meta(clause_text)
                risk = self.assess_clause_risk(clause_type, clause_text)

                # Additional heuristic risk upgrades based on benchmarks
                # e.g., perpetual NDA language
                if clause_type in ("nda", "confidentiality"):
                    if re.search(r"perpetual|in perpetuity", clause_text, re.IGNORECASE):
                        risk = "high"

                clauses.append({
                    "type": clause_type,
                    "text": clause_text,
                    "meta": meta,
                    "risk_level": risk
                })

        return clauses
    
    def assess_clause_risk(self, clause_type: str, clause_text: str) -> str:
        """Assess risk level of a clause"""
        high_risk_keywords = [
            "unlimited", "perpetual", "irrevocable", "sole discretion", "waive all rights",
            "forfeit", "unconditional", "absolute", "entire", "maximum"
        ]
        
        medium_risk_keywords = [
            "reasonable", "material breach", "substantial", "significant", "binding",
            "exclusive", "restrict", "prohibit"
        ]
        
        clause_lower = clause_text.lower()
        
        if any(keyword in clause_lower for keyword in high_risk_keywords):
            return "high"
        elif any(keyword in clause_lower for keyword in medium_risk_keywords):
            return "medium"
        else:
            return "low"
    
