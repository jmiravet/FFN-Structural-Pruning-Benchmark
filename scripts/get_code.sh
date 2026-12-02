#!/bin/bash
# Clona el código oficial de los métodos y bibliotecas en el commit exacto usado en la evaluación:
# models/metodos/<owner>_<repo> y models/bibliotecas/<owner>_<repo> (rutas de bench/c1bench/paths.py).
# Las copias parcheadas (bench/vendor/<repo>) se generan solas en la primera ejecución
# (bench/c1bench/compat.py: copia el repo y aplica bench/patches/<repo>.patch).
#   bash scripts/get_code.sh            (desde la raíz del repositorio)
set -e
cd "$(dirname "$0")/.."
get(){ # get <destino> <owner/repo> <commit>
  d="models/$1/$(echo $2 | tr / _)"
  if [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ]; then echo "SKIP $2"; return; fi
  rm -rf "$d"; mkdir -p "$d"
  git -C "$d" init -q
  git -C "$d" remote add origin "https://github.com/$2"
  git -C "$d" fetch -q --depth 1 origin "$3"
  git -C "$d" checkout -q FETCH_HEAD
  echo "OK $2 @ ${3:0:7}"
}
while read dest repo commit; do get "$dest" "$repo" "$commit"; done <<'EOF'
bibliotecas peremartra/optipfair eff530b3f534fe0f5071f934fda74e46350b2f16
bibliotecas VainF/Torch-Pruning e80127d7c6935c319a7dd6719b8a72e3c1fcbff9
metodos AIoT-MLSys-Lab/SVD-LLM 7538cca98880ff312a79a16252aab5a7b480fbe9
metodos c2d-usp/Efficient-LLMs-with-AMP 38d9312819304b0c50a188657bfca34cd393a1da
metodos CASIA-IVA-Lab/FLAP 3bb57db3449dd2fa04a5c2192de80e87e33be2b1
metodos Coello-dev/Putri a840e31c7ea11cbbacf37a5ba13d05835f7f7167
metodos hahnyuan/ASVD4LLM 863042743edb4c0dcc512a45534dea07df16b140
metodos horseee/LLM-Pruner 128a07d977f9b205d60ab14cfbc6a78f8a8e39d2
metodos iDEA-iSAIL-Lab-UIUC/NIRVANA 7234aead14d60d2919dbbfda64bdeae224351384
metodos jiwonsong-dev/SLEB d07129af60520e751087b8abb04a268a3c7ec861
metodos LCS2-IIITD/PruneNet 0b67c440a57a9ef53ce7dcd6d97fb45b6674239c
metodos ldery/Bonsai 2f911d789e4e426e8b0850414bcdcadc9fb52ce4
metodos locuslab/wanda 8e8fc87b4a2f9955baa7e76e64d5fce7fa8724a6
metodos mazumder-lab/OSSCAR 0bd78871ac3730dbd31154620f0a2b759081d76f
metodos microsoft/TransformerCompression 183cd92d8469bf3f1e979585a08dc382692bfbed
metodos MrGGLS/BlockPruner 821070741e7b45683e54ed986e6bf29f66a88d5d
metodos nanguoyu/model-folding-universal 498714a9e29e04b5038a4b7d0d47c393172bfa5b
metodos Nota-NetsPresso/shortened-llm 4031a9212aa0dbeec8f2ad504af9346c758b0147
metodos Qualcomm-AI-research/llm-surgeon 726734425b6866782048877bac0c0d90e8cb36b3
metodos SempraETY/Pruning-via-Merging 3b60b002a0963266e2f4ca78f133b4e091bc607a
metodos TUDa-HWAI/Basis_Sharing 1c021b6ce1d3932750b8cb9f7f0e08fa9acdf2c2
metodos wangqinsi1/Dobi-SVD 220ab55026dccfa520b68130d8ce88736a24e055
metodos WhatAboutMyStar/LLM_ACTIVATION 0038e498a835ff9ed898d0ef6e0bb33fc836808b
metodos wyxscir/CFSP b2d5b13af87ce41df60994af092e5c4245977af9
metodos ZiY-Wang/GRASPrune 666f4f04ec9e5e3218904df4d0935841bbd570fc
EOF
echo DONE
