#!/bin/sh
# Build the three Kaggle datasets behind task 0002: the BGE-M3 embedder,
# the BGE reranker v2 M3, and the BeIR NFCorpus corpus with its qrels.
#
# Usage:
#   scripts/kaggle_datasets.sh [DEST]      # download + lay out, print create cmds
#   PUSH=1 scripts/kaggle_datasets.sh [DEST]  # also run `kaggle datasets create`
#
# Downloads about 4.6 GB from Hugging Face into DEST
# (default: /tmp/ragloop-kaggle-datasets). Each dataset folder carries its
# dataset-metadata.json; file layouts mirror what
# notebooks/kaggle-nfcorpus-receipt.ipynb expects under /kaggle/input.
# Upstream licenses: bge-m3 MIT, bge-reranker-v2-m3 Apache-2.0,
# BeIR nfcorpus CC-BY-SA-4.0. Kaggle has no MIT slug, so the embedder
# dataset declares "other" with the MIT note in its description.

set -eu

DEST="${1:-/tmp/ragloop-kaggle-datasets}"
HF="https://huggingface.co"
OWNER="shrwnsan"

fetch() {
	# fetch <repo-type models|datasets> <repo> <path-in-repo> <dest-file>
	# Model files live at huggingface.co/<repo>/resolve/main/<path>; dataset
	# files carry the extra datasets/ segment. Downloads land at
	# <dest-file>.part and rename on success, so an interrupted run resumes
	# instead of silently caching a truncated file.
	case "$1" in
		models) prefix="" ;;
		datasets) prefix="datasets/" ;;
		*)
			printf 'unknown repo type: %s\n' "$1" >&2
			return 1
			;;
	esac
	url="$HF/$prefix$2/resolve/main/$3"
	target="$4"
	part="$target.part"
	mkdir -p "$(dirname "$target")"
	if [ -s "$target" ]; then
		printf '  %s (cached)\n' "$3"
		return
	fi
	printf '  %s\n' "$3"
	curl -sS -fL --retry 5 --retry-delay 3 --retry-all-errors -C - -o "$part" "$url"
	mv "$part" "$target"
}

fresh_dir() {
	# fresh_dir <dir>: move any previous layout aside (reversible, no rm)
	if [ -e "$1" ]; then
		mv "$1" "$1.bak.$$"
		printf 'moved previous %s to %s.bak.%s\n' "$1" "$1" "$$"
	fi
}

fetch_all() {
	# fetch_all <repo-type> <repo> <dest-dir> <path...>
	type="$1"; repo="$2"; dest="$3"
	shift 3
	for path in "$@"; do
		fetch "$type" "$repo" "$path" "$dest/$path"
	done
}

printf '== bge-m3 (~2.27 GB)\n'
DIR="$DEST/bge-m3"
fresh_dir "$DIR"
fetch_all models BAAI/bge-m3 "$DIR" \
	config.json pytorch_model.bin colbert_linear.pt sparse_linear.pt \
	sentencepiece.bpe.model tokenizer.json tokenizer_config.json \
	special_tokens_map.json config_sentence_transformers.json \
	modules.json sentence_bert_config.json
# Flat file tree: 11 files, well under Kaggle's 50 top-level-file cap.
# 1_Pooling, imgs, and onnx stay out: sentence-transformers artifacts and
# raster/ONNX exports that neither backend reads.
cat > "$DIR/dataset-metadata.json" <<EOF
{
  "title": "BGE-M3 embedding model",
  "id": "$OWNER/bge-m3",
  "licenses": [{"name": "other"}],
  "description": "BAAI/bge-m3 checkpoint (pytorch_model.bin, colbert and sparse linear heads, tokenizer). Upstream license: MIT, https://huggingface.co/BAAI/bge-m3. Kaggle has no MIT slug, so this dataset declares other."
}
EOF

printf '== bge-reranker-v2-m3 (~2.27 GB)\n'
DIR="$DEST/bge-reranker-v2-m3"
fresh_dir "$DIR"
fetch_all models BAAI/bge-reranker-v2-m3 "$DIR" \
	config.json model.safetensors sentencepiece.bpe.model \
	tokenizer.json tokenizer_config.json special_tokens_map.json
cat > "$DIR/dataset-metadata.json" <<EOF
{
  "title": "BGE reranker v2 M3",
  "id": "$OWNER/bge-reranker-v2-m3",
  "licenses": [{"name": "apache-2.0"}],
  "description": "BAAI/bge-reranker-v2-m3 cross-encoder (model.safetensors, tokenizer). Apache-2.0, https://huggingface.co/BAAI/bge-reranker-v2-m3."
}
EOF

printf '== beir-nfcorpus (~6 MB)\n'
DIR="$DEST/beir-nfcorpus"
fresh_dir "$DIR"
# Kaggle CLI uploads skip subdirectories and archives stay packed on
# Kaggle, so the cache layout is encoded in flat file names with "__"
# as the path separator; the receipt notebook decodes them.
fetch datasets BeIR/nfcorpus corpus/corpus-00000-of-00001.parquet \
	"$DIR/BeIR__nfcorpus__corpus__corpus-00000-of-00001.parquet"
fetch datasets BeIR/nfcorpus queries/queries-00000-of-00001.parquet \
	"$DIR/BeIR__nfcorpus__queries__queries-00000-of-00001.parquet"
for split in test dev train; do
	fetch datasets BeIR/nfcorpus-qrels "$split.tsv" \
		"$DIR/BeIR__nfcorpus-qrels__$split.tsv"
done
cat > "$DIR/dataset-metadata.json" <<EOF
{
  "title": "BeIR NFCorpus corpus and qrels",
  "id": "$OWNER/beir-nfcorpus",
  "licenses": [{"name": "CC-BY-SA-4.0"}],
  "description": "BeIR/nfcorpus parquet corpus and queries plus BeIR/nfcorpus-qrels TSV splits. File names encode the ragloop BeirDownloader cache layout: __ separates path segments (BeIR/nfcorpus, BeIR/nfcorpus-qrels). CC-BY-SA-4.0, https://huggingface.co/BeIR/nfcorpus."
}
EOF

printf '\nDatasets laid out under %s\n' "$DEST"
for name in bge-m3 bge-reranker-v2-m3 beir-nfcorpus; do
	if [ "${PUSH:-0}" = "1" ]; then
		kaggle datasets create -u -p "$DEST/$name"
	else
		printf '  kaggle datasets create -u -p %s/%s\n' "$DEST" "$name"
	fi
done
printf 'After creation, verify each file tree with: kaggle datasets files %s/<slug>\n' "$OWNER"
printf 'and that the pages are public: curl -s -o /dev/null -w "%%{http_code}" \\\n'
printf '  https://www.kaggle.com/datasets/%s/<slug>   # expect 200\n' "$OWNER"
