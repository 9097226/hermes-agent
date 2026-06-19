"""Smoke test for expanded Gate Analyzer patterns."""
import sys
sys.path.insert(0, r'D:\Hermes\hermes-agent')
from agent.gate_analyzer import analyze_request

tests = [
    # (query, expected_type_hint, expected_path)
    ("query the sqlite database sales.db", "db_query", "code_only"),
    ("compare file a.txt and b.txt", "file_diff", "code_only"),
    ("unzip archive.zip to ./output", "archive_extract", "code_only"),
    ("resize photo.jpg to 800x600", "image_process", "code_only"),
    ("convert logo.png to webp", "image_convert", "code_only"),
    ("compress screenshot.png", "image_convert", "code_only"),
    ("ping 8.8.8.8 and check network", "network_diag", "code_only"),
    ("replace all TODO with DONE in *.py", "text_replace", "code_only"),
    ("checksum of important.dat", "checksum_op", "code_only"),
    ("grep for error in /var/log/", "text_grep", "code_only"),
    ("zip all files into backup.zip", "archive_create", "code_only"),
    ("git log --oneline", "git_query", "code_only"),
    ("show cpu and memory usage", "hw_info", "code_only"),
    ("install the requests package", "package_op", "code_only"),
    ("check if internet is working", "conn_check", "code_only"),
    ("convert data.json to csv format", "format_converter", "code_only"),
    ("count how many lines in src/", "count_operation", "code_only"),
    ("统计 src 目录有多少文件", "count_operation", "code_only"),
    ("运行这个项目的测试", "run_tests", "code_only"),
    ("查找所有包含 TODO 的文件", "file_search", "code_only"),
    ("分析这个日志文件并总结错误", "data_analysis", "code_then_llm"),
    # Negative tests (should go to LLM)
    ("why does neural network scaling work", None, "llm_only"),
    ("design a new API architecture for microservices", None, "llm_only"),
    ("what is the philosophical meaning of consciousness", None, "llm_only"),
    ("write a poem about autumn", None, "llm_only"),
]

passed = 0
failed = 0
for query, expected_hint, expected_path in tests:
    r = analyze_request(query)
    type_ok = expected_hint is None or expected_hint in r.reason
    path_ok = r.recommended_path == expected_path

    if type_ok and path_ok:
        passed += 1
        print(f"  PASS  [{r.recommended_path:12s}] {r.reason[:70]}")
    else:
        failed += 1
        print(f"  FAIL  [{r.recommended_path:12s}] Expected {expected_hint or 'llm_only'} | Got: {r.reason[:70]}")
        print(f"         Query: {query}")

print(f"\n{passed}/{passed+failed} passed, {failed} failed")
if failed > 0:
    sys.exit(1)
else:
    print("ALL GATE ANALYZER TESTS PASSED")
