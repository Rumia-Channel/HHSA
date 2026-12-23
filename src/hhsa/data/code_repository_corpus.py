"""Static-only source archive reader and repository-aware context construction.

No checkout or execution. GitHub writes the commit into the pax global comment.
License checks are repository-level with a conservative per-file denylist.
"""

from __future__ import annotations

import re
import tarfile
import urllib.request
from hashlib import sha256
from pathlib import PurePosixPath

REPOS = [
    "numpy/numpy",
    "scipy/scipy",
    "pandas-dev/pandas",
    "pytorch/vision",
    "triton-lang/triton",
    "huggingface/accelerate",
    "huggingface/transformers",
    "pydantic/pydantic",
    "django/django",
    "psf/requests",
    "pallets/flask",
    "python/cpython",
    "serde-rs/serde",
    "tokio-rs/tokio",
    "rust-lang/cargo",
    "rust-lang/regex",
    "denoland/deno",
    "golang/go",
    "prometheus/prometheus",
    "kubernetes/client-go",
    "gin-gonic/gin",
    "grpc/grpc-go",
    "vuejs/core",
    "microsoft/TypeScript",
    "facebook/react",
    "nodejs/undici",
    "apache/commons-lang",
    "google/guava",
    "apache/kafka",
    "apache/spark",
    "google/googletest",
    "apache/arrow",
    "pybind/pybind11",
    "fmtlib/fmt",
    "scikit-learn/scikit-learn",
    "matplotlib/matplotlib",
]
EXT = {
    "py": "Python",
    "pyx": "Cython",
    "c": "C",
    "cpp": "C++",
    "cc": "C++",
    "h": "C/C++",
    "hpp": "C++",
    "rs": "Rust",
    "cu": "CUDA",
    "cuh": "CUDA",
    "go": "Go",
    "ts": "TypeScript",
    "tsx": "TypeScript",
    "js": "JavaScript",
    "java": "Java",
    "scala": "Scala",
    "md": "Markdown",
    "rst": "reStructuredText",
    "toml": "TOML",
    "yaml": "YAML",
}
DENY = re.compile(
    r"(^|/)(vendor(ed)?|third[-_]?party|extern(al)?s?|node_modules|build|dist|generated|fixtures?|snapshots?|data|testdata|\.github|\.git|assets|benchmarks?|deps|bundled|contrib|locales|migrations|secrets?)(/|$)|\.min\.|\.lock|\.pb\.|\.generated\.|credentials|private[-_]key",
    re.IGNORECASE,
)
SECRET = re.compile(
    r"-----BEGIN (?:\w+ )?PRIVATE KEY|AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|(?i:(?:password|secret|api_key|access_token)\s*[:=]\s*[\'\"][^\'\"\n]{10,})"
)
LICENSES = {
    "Apache-2.0": "apache license version 2.0",
    "MIT": "permission is hereby granted, free of charge",
    "BSD-3-Clause": "redistribution and use in source and binary forms",
    "PSF-2.0": "python software foundation license version 2",
    "ISC": "permission to use, copy, modify, and/or distribute",
}


def archive(repo, ref="HEAD", docs=False):
    url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    sources = {}
    licenses = {}
    with (
        urllib.request.urlopen(url, timeout=100) as response,
        tarfile.open(fileobj=response, mode="r|gz", bufsize=262144) as tar,
    ):
        for entry in tar:
            if not entry.isfile() or entry.size > 1_000_000:
                continue
            path = entry.name.partition("/")[2]
            if re.fullmatch(
                r"LICEN[SC]E(?:[-._]\w+)?(?:\.txt|\.md)?", path, re.IGNORECASE
            ):
                licenses[path] = tar.extractfile(entry).read().decode("utf8", "replace")
                continue
            if path.split(".")[-1] not in EXT or DENY.search(path) or entry.size < 300:
                continue
            if docs and not path.endswith(".md"):
                continue
            try:
                text = tar.extractfile(entry).read().decode("utf8")
            except UnicodeDecodeError:
                continue
            if (
                "\0" in text
                or SECRET.search(text)
                or re.search(
                    r"auto[- ]?generated|generated (?:file|by)|do not edit|SPDX-License-Identifier: (?:[AL]?GPL|MPL)|GNU (?:Lesser )?General Public",
                    text[:3000],
                    re.IGNORECASE,
                )
            ):
                continue
            if max(map(len, text.splitlines()), default=0) > 1300:
                continue
            sources[path] = text
        commit = tar.pax_headers["comment"].strip()
    if not re.fullmatch("[a-f0-9]{40}", commit) or (ref != "HEAD" and ref != commit):
        raise ValueError(commit)
    for lic, pattern in LICENSES.items():
        for path, text in sorted(licenses.items()):
            norm = " ".join(text.lower().split())
            if pattern not in norm:
                continue
            if (
                lic == "BSD-3-Clause"
                and "neither the name" not in norm
                and "may not be used to endorse" not in norm
            ):
                lic = "BSD-2-Clause"
            if repo == "python/cpython":
                lic = "PSF-2.0"
            return sources, {
                "author_or_repository": repo,
                "source_revision": commit,
                "license": lic,
                "license_evidence": f"https://github.com/{repo}/blob/{commit}/{path}",
                "license_sha256": sha256(text.encode()).hexdigest(),
            }
    raise ValueError(f"No allowed root license: {list(licenses)}")


def is_check(path):
    return bool(
        re.search(
            r"(^|[/_.])(?:tests?|specs?)(?:[/_.]|$)|Test\.java$", path, re.IGNORECASE
        )
    )


def structures(files):
    """Evidence labels are conservative lexical approximations, not build results."""
    if len(files) == 1:
        return ["CODE-A"]
    labels = ["CODE-B"]
    impl = "\n".join(
        t for p, t in files if not is_check(p) and not p.endswith((".md", ".rst"))
    )
    checks = "\n".join(t for p, t in files if is_check(p))
    docs = "\n".join(t for p, t in files if p.endswith((".md", ".rst")))
    definitions = set(re.findall(r"\b(?:def|class|fn|func|function)\s+(\w{4,})", impl))
    calls = set(re.findall(r"\b(\w{4,})\s*\(", checks))
    if any(impl.count(n + "(") > 1 for n in sorted(definitions)[:100]):
        labels.append("CODE-C")
    if definitions & calls:
        labels.append("CODE-D")
        if docs and any(n in docs for n in definitions & calls):
            labels.append("CODE-E")
    if re.search(
        r'PyMethodDef|PYBIND11_MODULE|PyModuleDef|extern "C"|__global__|@triton\.jit|NAPI_MODULE',
        impl,
    ) and (len({p.split(".")[-1] for p, t in files}) > 1 or "@triton.jit" in impl):
        labels.append("CODE-F")
    if (
        re.search(r"config|options", impl, re.IGNORECASE)
        and re.search("parse|load|decode", impl, re.IGNORECASE)
        and re.search("validate|raise |assert |error", impl, re.IGNORECASE)
    ):
        labels.append("CODE-G")
    if any(
        impl.count(n + "(") > 1 or n + "(" in checks
        for n in re.findall(r"class (\w+)\s*\(\w+", impl)
    ):
        labels.append("CODE-H")
    return labels


def bundle(files, metadata):
    repo = metadata["author_or_repository"]
    rev = metadata["source_revision"]
    bounds = []
    blocks = []
    pos = 0
    for path, body in files:
        lang = EXT[path.split(".")[-1]]
        module = str(PurePosixPath(path).with_suffix("")).replace("/", ".")
        file_id = sha256((repo + "/" + path).encode()).hexdigest()
        header = f"\n<<<repo={repo} path={path} language={lang} module={module} id={file_id}>>>\n"
        start = pos + len(header)
        pos = start + len(body)
        bounds.append(
            {
                "path": path,
                "language": lang,
                "module": module,
                "file_id": file_id,
                "sha256": sha256(body.encode()).hexdigest(),
                "start": start,
                "end": pos,
            }
        )
        blocks.extend([header, body])
    types = structures(files)
    return dict(
        **metadata,
        text="".join(blocks),
        file_boundaries_where_applicable=bounds,
        language="code",
        domain="source_code",
        source_family="github",
        family="repo:" + repo.lower(),
        title=repo + "/" + files[0][0],
        source_url=f"https://github.com/{repo}/blob/{rev}/{files[0][0]}",
        document_type=types[-1],
        structural_types=types,
    )


def repository(repo, ref="HEAD", limit=5_500_000):
    sources, metadata = archive(repo, ref)

    # Keep adjacent packages together; interleave related implementations and checks by stem.
    def key(p):
        path = PurePosixPath(p)
        return (
            re.sub(r"(^|/)tests?(/|$)", r"\1", str(path.parent)),
            re.sub(r"^test_|_test$", "", path.stem),
            p,
        )

    pending = []
    length = total = 0
    seen = set()
    for path in sorted(sources, key=key):
        text = sources[path]
        digest = sha256(text.encode()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        if total >= limit:
            break
        if len(text) > 190000:
            yield bundle([(path, text)], metadata)
            total += len(text)
            continue
        pending.append((path, text))
        length += len(text)
        total += len(text)
        if length >= 330000:
            yield bundle(pending, metadata)
            pending = []
            length = 0
    if length > 20000:
        yield bundle(pending, metadata)
