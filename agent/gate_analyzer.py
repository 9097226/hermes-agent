"""
Code-First Analysis Gate for Hermes Agent.

Addresses the "everything-is-an-LLM-problem" anti-pattern: Hermes currently
routes ALL user requests through the LLM, even tasks that could be solved
deterministically with scripts. This module sits before the LLM loop and
answers the question: "Can this be done with code instead?"

Inspired by SOUL.md's analysis gate architecture.

Pipeline:
    User request → Gate Analyzer → If mechanical → Route to code executor
                                 → If reasoning  → Route to LLM agent loop
                                 → If mixed      → Split: code preprocessing + LLM analysis
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class CognitiveType(Enum):
    """What kind of thinking does this task require?"""
    MECHANICAL = "mechanical"    # Deterministic: sorting, counting, formatting, converting
    TRANSFER = "transfer"         # Moving/transforming data between formats
    REASONING = "reasoning"       # Semantic understanding, judgment, comparison
    MIXED = "mixed"               # Requires both code + LLM


class TaskSize(Enum):
    SMALL = "small"      # Single step, quick
    MEDIUM = "medium"    # Multiple steps, structured
    LARGE = "large"      # Many steps, high complexity


class RiskLevel(Enum):
    LOW = "low"          # Read-only, no side effects
    MEDIUM = "medium"    # Writes files, modifies state
    HIGH = "high"        # Deletes, commits, deploys, accesses secrets


@dataclass
class GateAnalysis:
    """Result of the gate analysis — determines execution path."""
    can_use_code: bool
    cognitive_type: CognitiveType
    task_size: TaskSize
    risk: RiskLevel
    recommended_path: str  # "code_only", "code_then_llm", "llm_only", "parallel"
    script_template: str = ""  # If code_only, suggested script
    precheck_commands: List[str] = field(default_factory=list)
    reason: str = ""


# ---------------------------------------------------------------------------
# Pattern matching — deterministic task detection
# ---------------------------------------------------------------------------

# Tasks that can be done with pure scripts (no LLM needed at all)
PURE_CODE_PATTERNS = [
    # Chinese deterministic tasks
    (r"(?:统计|计算|数一数).*?(?:文件|目录|行数|字数|数量|记录)", "计数统计", "count_operation"),
    (r"(?:运行|执行).*?(?:测试|测试套件|pytest|unittest)", "运行测试", "run_tests"),
    (r"(?:查找|搜索|定位).*?(?:所有|全部)?.*?(?:文件|目录)", "文件搜索", "file_search"),
    (r"(?:校验|验证|检查).*?(?:格式|结构|完整性|schema)", "格式校验", "schema_validation"),
    # Data transformation
    (r"(?:convert|transform|change)\s+.*\b(json|xml|yaml|csv|markdown|html)\b.*\b(to|into)\b.*\b(json|xml|yaml|csv|markdown|html)\b", "格式转换", "format_converter"),
    (r"(?:sort|order|arrange)\s+.*\b(?:by|according to)\b", "排序", "sort_operation"),
    (r"(?:count|how many|number of)\s+(?:files?|lines?|words?|items?|records?)", "计数统计", "count_operation"),
    (r"(?:find|search|locate)\s+(?:all|every)\s+(?:files?|directories?)\s+(?:with|containing|named)", "文件搜索", "file_search"),
    (r"(?:rename|move|copy)\s+(?:all|every|the)\s+(?:files?|directories?)", "批量重命名/移动", "batch_file_ops"),
    (r"(?:merge|combine|join)\s+.*\b(?:files?|pdfs?|csvs?|documents?|sheets?)\b", "合并文件", "merge_operation"),
    (r"(?:split|divide|separate)\s+.*\b(?:into|by)\b", "分割操作", "split_operation"),
    (r"(?:extract|pull|get)\s+.*\b(?:email|phone|url|date|number|pattern)\b", "正则提取", "regex_extraction"),
    (r"(?:clean|remove|strip|delete)\s+(?:duplicates?|empty|blank|whitespace)", "去重/清理", "dedup_clean"),
    (r"(?:check|verify|validate)\s+.*\b(?:format|schema|structure|integrity)\b", "格式校验", "schema_validation"),
    # System operations
    (r"(?:disk|drive|space|storage)\s+(?:usage|free|available|capacity)", "磁盘空间", "disk_check"),
    (r"(?:list|show|display)\s+(?:running|active)\s+(?:processes?|services?|tasks?)", "进程列表", "process_list"),
    (r"(?:what|which)\s+(?:version|versions?)\s+(?:of|is|are)", "版本查询", "version_check"),
    # Code operations
    (r"(?:run|execute)\s+(?:the\s+)?(?:tests?|test suite|pytest|unittest)", "运行测试", "run_tests"),
    (r"(?:format|beautify|prettify)\s+(?:the\s+)?(?:code|file)", "代码格式化", "code_format"),
    (r"(?:lint|check style)\s+(?:the\s+)?(?:code|file)", "代码检查", "lint_check"),
    # Database operations
    (r"(?:query|run sql|execute sql|select|insert into|update|delete from|create table)\s+", "数据库操作", "db_query"),
    (r"(?:migrate|migration|alembic|flyway)\s+(?:database|db)", "数据库迁移", "db_migrate"),
    # Git operations
    (r"(?:git)\s+(?:log|diff|blame|show|status|branch|tag|stash)\b", "Git查询", "git_query"),
    (r"(?:git)\s+(?:clone|pull|fetch|checkout|reset|revert|cherry-pick)\b", "Git操作", "git_action"),
    # Image/video processing
    (r"(?:resize|scale|crop|rotate|flip)\s+(?:the|this|an|all)?\s*(?:image|photo|picture|img|\.?(?:png|jpg|jpeg|webp|gif|bmp))", "图片处理", "image_process"),
    (r"(?:convert|compress|optimize)\s+(?:the|this|an|all)?\s*(?:image|photo|picture|\w+\.(?:png|jpg|jpeg|webp|gif|bmp))", "图片转换/压缩", "image_convert"),
    (r"(?:extract|grab|get)\s+(?:frames?|audio|subtitle)\s+(?:from|of)", "视频/音频提取", "media_extract"),
    # File comparison
    (r"(?:compare|diff|difference)\s+(?:file|document|text)", "文件比较", "file_diff"),
    (r"(?:diff|compare)\s+(?:between\s+)?(?:these|the|two)\s+(?:files?|documents?|texts?)", "文件比较", "file_diff"),
    (r"(?:checksum|hash|md5|sha)\s+(?:of|for|the)", "校验和", "checksum_op"),
    # Archive operations
    (r"(?:zip|compress|archive|tar|gzip)\s+(?:the|this|these|all)?\s*(?:files?|directory|folder)", "压缩", "archive_create"),
    (r"(?:unzip|extract|decompress|unpack|untar)\s+(?:the|this|an?)", "解压", "archive_extract"),
    # Package management
    (r"(?:install|uninstall|update|upgrade)\s+(?:the|a|an|some|all)?\s*(?:\w+\s+)?(?:package|module|library|dependency|plugin|extension)", "包管理", "package_op"),
    (r"(?:pip|npm|yarn|cargo|go get|gem install|brew install)\s+", "包安装命令", "package_install"),
    # Network diagnostics
    (r"(?:ping|traceroute|nslookup|dig|netstat|ifconfig|ipconfig)\s+", "网络诊断", "network_diag"),
    (r"(?:check|test|verify)\s+(?:if\s+)?(?:internet|network|connection|connectivity|dns|online)", "连接检测", "conn_check"),
    # Text processing
    (r"(?:grep|search|find)\s+(?:for|all|the)\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+(?:in|across|within)", "文本搜索", "text_grep"),
    (r"(?:replace|substitute|change)\s+(?:all|every)\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s+(?:with|to)\s+(?:'[^']*'|\"[^\"]*\"|\S+)", "文本替换", "text_replace"),
    # Monitoring
    (r"(?:monitor|watch|track|log)\s+(?:cpu|memory|disk|network|process|resource)", "系统监控", "sys_monitor"),
    (r"(?:show|display|get|check)\s+(?:cpu|memory|ram|disk|gpu|temperature|battery)", "硬件信息", "hw_info"),
]

# Tasks that benefit from code preprocessing before LLM
CODE_PREPROCESS_PATTERNS = [
    (r"(?:分析|审查|检查|研究).*?(?:日志|数据|报告|csv|json|文件)", "数据分析", "data_analysis"),
    (r"(?:总结|摘要|概括).*?(?:文档|文章|论文|文件)", "文档总结", "doc_summary"),
    (r"(?:重构|改写|重组).*?(?:代码|文件|函数|类|模块)", "代码重构", "code_refactor"),
    (r"(?:analyze|review|examine|study)\s+(?:this|the|a)\s+(?:log|data|report|csv|json|file)", "数据分析", "data_analysis"),
    (r"(?:summarize|summar[yi]se)\s+(?:this|the|a)\s+(?:document|article|paper|file)", "文档总结", "doc_summary"),
    (r"(?:refactor|rewrite|restructure)\s+(?:this|the)\s+(?:code|file|function|class|module)", "代码重构", "code_refactor"),
    (r"(?:explain|what does|how does)\s+(?:this|the)\s+(?:code|error|bug|issue)", "代码解释", "code_explain"),
    (r"(?:compare|diff|contrast)\s+(?:these|two|the)", "比较分析", "comparison"),
]

# Paths commonly used for script generation
SCRIPTS_DIR = Path.home() / ".hermes" / "generated_scripts"


def _ensure_scripts_dir() -> Path:
    """Create scripts directory if it doesn't exist."""
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    return SCRIPTS_DIR


# ---------------------------------------------------------------------------
# Script generators — produce executable scripts for common tasks
# ---------------------------------------------------------------------------


def _generate_format_converter(user_request: str) -> Optional[str]:
    """Generate a format conversion script."""
    # Extract source and target formats
    formats = re.findall(r'\b(json|xml|yaml|csv|markdown|html|toml|ini)\b', user_request.lower())
    if len(formats) < 2:
        return None

    src, dst = formats[0], formats[1]

    # Extract file path if present
    file_match = re.search(r'(?:["\']|`)?([\w./\\-]+\.' + src + r')(?:["\']|`)?', user_request)
    input_file = file_match.group(1) if file_match else f"input.{src}"
    output_file = input_file.replace(f".{src}", f".{dst}")

    script = f'''#!/usr/bin/env python3
"""Auto-generated format converter: {src} → {dst}"""
import sys

input_file = "{input_file}"
output_file = "{output_file}"

try:
'''
    if src == "json" and dst == "csv":
        script += '''    import json, csv
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list) and len(data) > 0:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    elif isinstance(data, dict):
        import csv
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            for k, v in data.items():
                writer.writerow([k, v])
    print(f"Converted {{input_file}} → {{output_file}}")
'''
    elif src == "csv" and dst == "json":
        script += '''    import json, csv
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Converted {{input_file}} → {{output_file}} ({{len(data)}} rows)")
'''
    else:
        script += f'''    print("Format converter for {src} → {dst} not yet templated.")
    print("Use pandoc:  pandoc {{input_file}} -o {{output_file}}")
    sys.exit(1)
'''

    script += '''
except FileNotFoundError:
    print(f"Error: File not found: {input_file}")
    sys.exit(1)
except Exception as e:
    print(f"Error: {e}")
    sys.exit(1)
'''
    return script


def _generate_file_search(user_request: str) -> Optional[str]:
    """Generate a file search script."""
    # Extract search parameters
    pattern_match = re.search(r'(?:named|containing|with)\s+["\']?([\w.*-]+)["\']?', user_request)
    pattern = pattern_match.group(1) if pattern_match else "*"

    ext_match = re.search(r'\.(\w+)\s+files?', user_request)
    extension = ext_match.group(1) if ext_match else ""

    if extension:
        pattern = f"*.{extension}"

    dir_match = re.search(r'(?:in|under|inside)\s+["\']?([\w./\\-]+)["\']?', user_request)
    search_dir = dir_match.group(1) if dir_match else "."

    script = f'''#!/usr/bin/env python3
"""Auto-generated file search script."""
import os
from pathlib import Path

search_dir = "{search_dir}"
pattern = "{pattern}"

found = []
for root, dirs, files in os.walk(search_dir):
    for file in files:
        from fnmatch import fnmatch
        if fnmatch(file, pattern) or ("{pattern}" in file and "{pattern}" != "*"):
            full_path = os.path.join(root, file)
            size = os.path.getsize(full_path)
            found.append((full_path, size))

found.sort(key=lambda x: x[0])

print(f"Found {{len(found)}} files matching '{pattern}':")
for path, size in found:
    size_str = f"{{size:,}} bytes" if size < 1024*1024 else f"{{size/1024/1024:.1f}} MB"
    print(f"  {{path}}  ({{size_str}})")
'''
    return script


def _generate_count_script(user_request: str) -> Optional[str]:
    """Generate a counting script."""
    what_match = re.search(r'(?:count|how many|number of)\s+(.*?)(?:\s+(?:in|of|from|at)\s+|$)', user_request)
    what = what_match.group(1).strip() if what_match else "items"

    path_match = re.search(r'(?:in|of|from)\s+["\']?([\w./\\-]+)["\']?', user_request)
    path = path_match.group(1) if path_match else "."

    if "file" in what.lower():
        script = f'''#!/usr/bin/env python3
"""Auto-generated count script."""
import os
from pathlib import Path

path = "{path}"
count = sum(1 for _ in Path(path).rglob("*") if _.is_file())
print(f"Total files in {{path}}: {{count}}")
'''
    elif "line" in what.lower():
        script = f'''#!/usr/bin/env python3
"""Auto-generated count script."""
import os
from pathlib import Path

path = "{path}"
total_lines = 0

for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith(('.py', '.js', '.ts', '.md', '.txt', '.json', '.yaml', '.yml', '.html', '.css')):
            try:
                filepath = os.path.join(root, file)
                with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                    total_lines += sum(1 for _ in f)
            except Exception:
                pass

print(f"Total lines in {{path}}: {{total_lines}}")
'''
    else:
        script = f'''#!/usr/bin/env python3
"""Auto-generated count script."""
# Generic count — adjust as needed
import os
path = "{path}"
items = os.listdir(path)
print(f"Items in {{path}}: {{len(items)}}")
for item in sorted(items):
    full = os.path.join(path, item)
    print(f"  {{item}}{{'/' if os.path.isdir(full) else ''}}")
'''
    return script


def _generate_file_diff(user_request: str) -> Optional[str]:
    """Generate a file comparison script."""
    paths = re.findall(r'["\']?([\w./\\-]+\.[\w]+)["\']?', user_request)
    if len(paths) < 2:
        return None

    f1, f2 = paths[0], paths[1]
    return f'''#!/usr/bin/env python3
"""Auto-generated file diff script."""
import difflib

file1 = "{f1}"
file2 = "{f2}"

with open(file1, 'r', encoding='utf-8', errors='replace') as f:
    lines1 = f.readlines()
with open(file2, 'r', encoding='utf-8', errors='replace') as f:
    lines2 = f.readlines()

diff = list(difflib.unified_diff(lines1, lines2, fromfile=file1, tofile=file2))
if diff:
    print(''.join(diff))
    added = sum(1 for l in diff if l.startswith('+') and not l.startswith('+++'))
    removed = sum(1 for l in diff if l.startswith('-') and not l.startswith('---'))
    print(f"\\n{{added}} lines added, {{removed}} lines removed")
else:
    print("Files are identical.")
'''


def _generate_archive_script(user_request: str) -> Optional[str]:
    """Generate an archive create/extract script."""
    is_extract = bool(re.search(r'(?:unzip|extract|decompress|unpack|untar)', user_request, re.IGNORECASE))

    file_match = re.search(r'["\']?([\w./\\-]+\.(?:zip|tar|gz|bz2|xz|7z))["\']?', user_request)
    if not file_match:
        return None

    archive = file_match.group(1)

    if is_extract:
        dest = re.search(r'(?:to|into|in)\s+["\']?([\w./\\-]+)["\']?', user_request)
        dest_dir = dest.group(1) if dest else "."
        return f'''#!/usr/bin/env python3
"""Auto-generated archive extractor."""
import zipfile, tarfile, os, sys

archive = "{archive}"
dest_dir = "{dest_dir}"
os.makedirs(dest_dir, exist_ok=True)

if archive.endswith('.zip'):
    with zipfile.ZipFile(archive, 'r') as zf:
        zf.extractall(dest_dir)
        print(f"Extracted {{len(zf.namelist())}} files to {{dest_dir}}")
elif archive.endswith(('.tar', '.gz', '.bz2', '.xz')):
    with tarfile.open(archive, 'r:*') as tf:
        tf.extractall(dest_dir)
        print(f"Extracted {{len(tf.getnames())}} files to {{dest_dir}}")
else:
    print(f"Unsupported archive format: {{archive}}")
    sys.exit(1)
'''
    else:
        files = re.findall(r'["\']?([\w./\\-]+)["\']?', user_request)
        target_files = [f for f in files if '.' in f and not f.endswith(('.zip', '.tar', '.gz'))]
        if not target_files:
            target_files = ["*"]
        return f'''#!/usr/bin/env python3
"""Auto-generated archiver."""
import zipfile, os, sys, glob

output = "{archive}"
targets = {target_files}

with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as zf:
    for pattern in targets:
        for filepath in glob.glob(pattern, recursive=True):
            if os.path.isfile(filepath) and filepath != output:
                zf.write(filepath)
                print(f"Added: {{filepath}}")

print(f"\\nCreated {{output}} ({{zf.fp.tell() if hasattr(zf, 'fp') else 'done'}})")
'''


def _generate_image_script(user_request: str) -> Optional[str]:
    """Generate an image processing script (uses Pillow if available, else ffmpeg)."""
    file_match = re.search(r'["\']?([\w./\\-]+\.(?:png|jpg|jpeg|webp|gif|bmp|tiff))["\']?', user_request)
    if not file_match:
        return None

    input_file = file_match.group(1)

    # Detect operation type
    if re.search(r'resize|scale', user_request, re.IGNORECASE):
        size_match = re.search(r'(\d+)\s*x\s*(\d+)|(\d+)\s*(?:px|pixels)', user_request)
        w = size_match.group(1) or size_match.group(3) if size_match else "800"
        h = size_match.group(2) if size_match and size_match.group(2) else "600"
        return f'''#!/usr/bin/env python3
"""Auto-generated image resizer."""
try:
    from PIL import Image
    img = Image.open("{input_file}")
    img = img.resize(({w}, {h}), Image.LANCZOS)
    output = "{input_file}".rsplit('.', 1)[0] + "_resized." + "{input_file}".rsplit('.', 1)[1]
    img.save(output)
    print(f"Resized to {{img.size}} -> {{output}}")
except ImportError:
    print("Pillow not installed. Install with: pip install Pillow")
'''
    elif re.search(r'convert|format', user_request, re.IGNORECASE):
        dst = re.search(r'(?:to|as|into)\s+(png|jpg|jpeg|webp|gif|bmp)', user_request, re.IGNORECASE)
        dst_fmt = dst.group(1).lower() if dst else "png"
        return f'''#!/usr/bin/env python3
"""Auto-generated image converter."""
try:
    from PIL import Image
    img = Image.open("{input_file}")
    output = "{input_file}".rsplit('.', 1)[0] + ".{dst_fmt}"
    if "{dst_fmt}" in ("jpg", "jpeg") and img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.save(output, format="{dst_fmt.upper()}", quality=95)
    print(f"Converted to {{output}}")
except ImportError:
    print("Pillow not installed. Install with: pip install Pillow")
'''
    elif re.search(r'compress|optimize', user_request, re.IGNORECASE):
        return f'''#!/usr/bin/env python3
"""Auto-generated image compressor."""
try:
    from PIL import Image
    import os
    img = Image.open("{input_file}")
    output = "{input_file}".rsplit('.', 1)[0] + "_compressed." + "{input_file}".rsplit('.', 1)[1]
    original_size = os.path.getsize("{input_file}")
    img.save(output, optimize=True, quality=85)
    compressed_size = os.path.getsize(output)
    ratio = (1 - compressed_size / original_size) * 100
    print(f"Compressed: {{original_size}} -> {{compressed_size}} bytes ({{ratio:.1f}}% reduction)")
except ImportError:
    print("Pillow not installed. Install with: pip install Pillow")
'''

    return None


def _generate_db_query(user_request: str) -> Optional[str]:
    """Generate a database query script."""
    if re.search(r'sqlite', user_request, re.IGNORECASE):
        db_match = re.search(r'["\']?([\w./\\-]+\.(?:db|sqlite|sqlite3))["\']?', user_request)
        db_path = db_match.group(1) if db_match else "database.db"
        return f'''#!/usr/bin/env python3
"""Auto-generated SQLite query script."""
import sqlite3

db_path = "{db_path}"
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# List all tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()
print(f"Tables in {{db_path}}:")
for (name,) in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {{name}}")
    count = cursor.fetchone()[0]
    cursor.execute(f"PRAGMA table_info({{name}})")
    columns = [col[1] for col in cursor.fetchall()]
    print(f"  {{name}}: {{count}} rows, columns: {{', '.join(columns)}}")

conn.close()
'''
    elif re.search(r'postgres|psql|pg', user_request, re.IGNORECASE):
        return f'''#!/usr/bin/env python3
"""Auto-generated PostgreSQL query script."""
import subprocess, sys

# Run psql to list tables and counts
try:
    result = subprocess.run(
        ["psql", "-c", "\\dt+", "-c",
         "SELECT schemaname, tablename, n_live_tup AS row_count FROM pg_stat_user_tables ORDER BY n_live_tup DESC"],
        capture_output=True, text=True, timeout=30
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
except FileNotFoundError:
    print("psql not found. Ensure PostgreSQL client tools are installed.")
'''

    return None


def _generate_network_diag(user_request: str) -> Optional[str]:
    """Generate a network diagnostic script."""
    return '''#!/usr/bin/env python3
"""Auto-generated network diagnostic script."""
import subprocess, sys, socket

def run(cmd, timeout=10):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() or r.stderr.strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"
    except Exception as e:
        return str(e)

print("=== NETWORK DIAGNOSTICS ===\\n")

# DNS resolution
print("[DNS] Resolving google.com...")
try:
    ip = socket.gethostbyname("google.com")
    print(f"  google.com -> {ip}")
except Exception as e:
    print(f"  DNS FAILED: {e}")

# Ping
print("[PING] Testing connectivity...")
print(run("ping -n 3 8.8.8.8"))

# Basic HTTP check
print("[HTTP] Testing web connectivity...")
print(run("curl -s -o /dev/null -w '%{http_code}' --connect-timeout 5 https://httpbin.org/status/200"))

# Traceroute
print("[TRACE] Route to 8.8.8.8...")
print(run("tracert -h 5 -w 1000 8.8.8.8"))

print("\\n=== DIAGNOSTICS COMPLETE ===")
'''


def _generate_text_replace(user_request: str) -> Optional[str]:
    """Generate a text search-and-replace script."""
    search_match = re.search(r"(?:replace|substitute|change)\s+(?:all|every)\s+['\"](.+?)['\"]", user_request)
    replace_match = re.search(r"(?:with|to)\s+['\"](.+?)['\"]", user_request)
    file_match = re.search(r"(?:in|across|within)\s+['\"]?([\w.*/\\-]+)['\"]?", user_request)

    if not search_match or not replace_match:
        return None

    search = search_match.group(1)
    replace = replace_match.group(1)
    file_pattern = file_match.group(1) if file_match else "*.py"

    return f'''#!/usr/bin/env python3
"""Auto-generated text replacement script."""
import os, glob

search = "{search}"
replace = "{replace}"
pattern = "{file_pattern}"

files = glob.glob(pattern, recursive=True)
if not files:
    print(f"No files matching {{pattern}}")
    exit(1)

changed = 0
for filepath in files:
    if not os.path.isfile(filepath):
        continue
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    if search in content:
        new_content = content.replace(search, replace)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        count = content.count(search)
        print(f"  {{filepath}}: {{count}} replacements")
        changed += 1

print(f"\\nDone. Changed {{changed}} files.")
'''


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------


def analyze_request(user_message: str) -> GateAnalysis:
    """
    Analyze a user request to determine if it can be handled by code
    instead of the LLM agent loop.

    Returns a GateAnalysis with the recommended execution path.
    """

    msg_lower = user_message.lower()

    # Step 1: Check for pure-code tasks
    for pattern, label, task_type in PURE_CODE_PATTERNS:
        if re.search(pattern, msg_lower, re.IGNORECASE):
            # Generate appropriate script
            script = ""
            if task_type == "format_converter":
                script = _generate_format_converter(user_message) or ""
            elif task_type == "file_search":
                script = _generate_file_search(user_message) or ""
            elif task_type == "count_operation":
                script = _generate_count_script(user_message) or ""
            elif task_type == "db_query":
                script = _generate_db_query(user_message) or ""
            elif task_type == "file_diff":
                script = _generate_file_diff(user_message) or ""
            elif task_type == "archive_create" or task_type == "archive_extract":
                script = _generate_archive_script(user_message) or ""
            elif task_type == "image_process" or task_type == "image_convert":
                script = _generate_image_script(user_message) or ""
            elif task_type == "text_replace":
                script = _generate_text_replace(user_message) or ""
            elif task_type == "network_diag" or task_type == "conn_check":
                script = _generate_network_diag(user_message) or ""

            return GateAnalysis(
                can_use_code=True,
                cognitive_type=CognitiveType.MECHANICAL,
                task_size=TaskSize.SMALL,
                risk=RiskLevel.LOW,
                recommended_path="code_only",
                script_template=script,
                precheck_commands=[],
                reason=f"Matched pure-code pattern: {label} ({task_type})"
            )

    # Step 2: Check for code-preprocessing tasks
    for pattern, label, task_type in CODE_PREPROCESS_PATTERNS:
        if re.search(pattern, msg_lower, re.IGNORECASE):
            return GateAnalysis(
                can_use_code=True,
                cognitive_type=CognitiveType.MIXED,
                task_size=TaskSize.MEDIUM,
                risk=RiskLevel.MEDIUM,
                recommended_path="code_then_llm",
                script_template="",
                precheck_commands=[
                    "# Step 1: Extract structured data with scripts",
                    "# Step 2: Run statistics/summaries",
                    "# Step 3: Pass structured summary to LLM for final analysis",
                ],
                reason=f"Matched code-preprocess pattern: {label} ({task_type})"
            )

    # Step 3: Detect risk indicators
    risk = RiskLevel.LOW
    risk_indicators = [
        (r'\b(?:delete|remove|rm|uninstall|purge)\b', RiskLevel.HIGH),
        (r'\b(?:commit|push|deploy|publish|release)\b', RiskLevel.HIGH),
        (r'\b(?:secret|password|token|key|credential|api.key)\b', RiskLevel.HIGH),
        (r'\b(?:write|save|create|modify|edit|update|change|patch)\b', RiskLevel.MEDIUM),
    ]
    for pattern, level in risk_indicators:
        if re.search(pattern, msg_lower, re.IGNORECASE):
            _risk_order = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}
            if _risk_order[level] > _risk_order[risk]:
                risk = level

    # Step 4: Estimate task size
    task_size = TaskSize.SMALL
    if len(user_message) > 500 or user_message.count("\n") > 10:
        task_size = TaskSize.LARGE
    elif len(user_message) > 200 or user_message.count("\n") > 3:
        task_size = TaskSize.MEDIUM

    # Default: needs LLM
    return GateAnalysis(
        can_use_code=False,
        cognitive_type=CognitiveType.REASONING,
        task_size=task_size,
        risk=risk,
        recommended_path="llm_only",
        reason="No deterministic code pattern matched — requires semantic understanding"
    )


def generate_script_for_task(analysis: GateAnalysis, user_message: str) -> Optional[str]:
    """Generate and save a Python script for the analyzed task."""
    if not analysis.script_template:
        return None

    scripts_dir = _ensure_scripts_dir()
    import time
    timestamp = int(time.time())
    script_path = scripts_dir / f"task_{timestamp}.py"
    script_path.write_text(analysis.script_template, encoding="utf-8")
    os.chmod(script_path, 0o755)

    return str(script_path)
