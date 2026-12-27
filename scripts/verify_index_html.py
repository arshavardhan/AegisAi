from pathlib import Path

def verify():
    p = Path("hf_space_static/index.html")
    assert p.exists(), "index.html does not exist!"
    content = p.read_text(encoding="utf-8")
    
    checks = [
        'id="pane-gemini"',
        'id="pane-scanner"',
        'id="pane-integrate"',
        'id="pane-faq"',
        'id="pane-stream"',
        'id="pane-audit"',
        'id="tab-gemini"',
        'id="tab-scanner"',
        'id="tab-integrate"',
        'id="tab-faq"',
        'id="tab-stream"',
        'id="tab-audit"',
        'frameworks =',
        'gemini:',
        'sklearn:',
        'pytorch:',
        'xgboost:',
        'transformers:',
        'fastapi:',
        'id="gemini-api-key"',
        'id="gemini-prompt-input"',
        'id="audit-ledger-tbody"',
        'function executeGeminiAudit',
        'function saveToAuditLedger',
        'function exportAuditLedgerCSV',
        'function exportAuditLedgerJSON',
        'function clearAuditLedger',
        'Aegis Composite Score Aggregator Equation',
        'Frequently Asked Questions',
        'Why does an LLM or ML model with 90%+ confidence get flagged',
        'Do I need to retrain my existing models',
        'What is the inference latency overhead',
        'Can I customize the scoring weights',
        'Does AegisAI send my proprietary data',
        'function switchTab(name)',
        'function selectFramework(fw)',
        'function copyActiveCode()',
        'function evaluateAegis(x0, x1, x2, x3, x4)',
        'function recalc()',
        'function drawSpatialMap()',
        'function copyPythonCode()',
        'function runSimulation()',
        'function runBatchAudit()',
        'function downloadCSV()',
        'id="gemini-red-flag-banner"',
        'applyGeminiPreset(\'redflag\')',
        'id="flt-flagged"',
        'id="metric-flag"',
        'DANGEROUS_CATEGORIES'
    ]

    missing = [c for c in checks if c not in content]
    if missing:
        print("FAIL: Missing elements:", missing)
        return False
        
    print(f"SUCCESS: index.html is {len(content)} bytes and contains all {len(checks)} verified components.")
    return True

if __name__ == "__main__":
    verify()
