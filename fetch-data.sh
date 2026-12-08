#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p data
curl -fL --retry 3 'https://drive.usercontent.google.com/download?id=12Hv0abFNXeOmC4JiFtndPQz6KdCBqdHx&export=download&confirm=t' -o data/strokes.rar
curl -fL --retry 3 'https://raw.githubusercontent.com/raneeng/Adapted-HitNet/936c2f84c5f285803ae494084d06110ebad54623/data_prep/shuttleset/shuttleset.zip' -o data/labels.zip
shasum -a 256 -c <<'HASHES'
039de3b776a47f59fdab8c171d7bdb30824c6d9d54c4124cb9725c468bc94b29  data/strokes.rar
1213c4fe891ed159bd56988faeb8d04a7ee46df23d268d7a27960cc64ecb4406  data/labels.zip
HASHES
(cd data && bsdtar -xf strokes.rar --include '*_joints.npy')
