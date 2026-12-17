#!/usr/bin/env bash
# Fetch the official standalone judge and additional NLTK resources into the local cache.
set -euo pipefail
source scripts/local/env.sh
umask 077
rev=36e538d6c7fd293a810c662db36f2e359f87855d
archive=".cache/p2/IFBench-$rev.tar.gz"
mkdir -p .cache/p2
if [[ ! -s "$archive" ]]; then
    curl -fsSL --retry 2 "https://codeload.github.com/allenai/IFBench/tar.gz/$rev" -o "$archive.tmp"
    mv "$archive.tmp" "$archive"
fi
echo "9b6ec7d114c39001d7c2cd77581ced6e076fe50297ccaa87d953dfcda1f33a44  $archive" | sha256sum -c -
if [[ ! -d ".cache/p2/IFBench-$rev" ]]; then
    tar -xzf "$archive" -C .cache/p2
fi
test -s ".cache/p2/IFBench-$rev/evaluation_lib.py"
cd "$NLTK_DATA"
for name in corpora/stopwords taggers/averaged_perceptron_tagger_eng; do
    mkdir -p "$(dirname "$name")"
    if [[ ! -s "$name.zip" ]]; then
        curl -fsSL --max-time 45 --retry 2 "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/$name.zip" -o "$name.zip.tmp"
        mv "$name.zip.tmp" "$name.zip"
    fi
done
sha256sum -c <<'HASH'
48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b  corpora/stopwords.zip
6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b  taggers/averaged_perceptron_tagger_eng.zip
HASH
[[ -d corpora/stopwords ]] || python -m zipfile -e corpora/stopwords.zip corpora
[[ -d taggers/averaged_perceptron_tagger_eng ]] || python -m zipfile -e taggers/averaged_perceptron_tagger_eng.zip taggers
