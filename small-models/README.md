# Small models

The list of small models a Jetlink server offers for mixing. A small model is
one comma runs on its own device, so it is not driven by a Jetlink server on
its own; it is mixed with a big model (see `docs/models.md`).

A server fetches `small-models.json` from the `small-models` branch of this
repository (`https://raw.githubusercontent.com/rmonty/jetlink/small-models/small-models.json`)
at most once an hour, and with `jetlink models list --refresh`. It keeps the
last copy that parsed in `<cache>/registry/small-models.json`, so it works
offline, and falls back to the one model built into the server when it has
neither. A download that is not JSON, is of another schema or lists no usable
model is ignored.

This directory is the source of the branch. The branch holds only this file,
so a model can be added without a release.

## Format

```json
{
  "schema": 1,
  "models": [
    {
      "name": "comma small model (on-device)",
      "sha256": "350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82",
      "size": 69671018,
      "source": "commaai/openpilot_driving_models/.../big_driving_supercombo.onnx",
      "note": "For people; the server does not read it."
    }
  ]
}
```

| Field    | Read by the server | Meaning                                                      |
| -------- | ------------------ | ------------------------------------------------------------ |
| `name`   | yes                | What the page and `jetlink models list` show. Not empty.     |
| `sha256` | yes                | The ONNX file's SHA-256: 64 lowercase hex digits.            |
| `size`   | yes                | The file's size in bytes, above zero.                        |
| `source` | no                 | Where the file comes from, for people.                       |
| `note`   | no                 | Anything worth knowing.                                      |

An entry with a bad field is dropped and the rest are kept; the list keeps its
first 50 entries. Two entries with one `sha256` count once.

## Adding a model

The server downloads the file by its hash and size from comma's Git LFS
servers (the same ones the big models come from), so the file has to be on
comma's LFS storage: a model in `commaai/openpilot_driving_models` or another
comma repository.

1. Get the ONNX file and compute its SHA-256 and size
   (`sha256sum model.onnx`, `stat -c %s model.onnx`). Both must be exactly the
   Git LFS pointer's `oid sha256:` and `size`.
2. Add an entry to `small-models.json` and check it parses (`python -m json.tool small-models.json`).
3. Put the file at the root of the `small-models` branch: `git switch small-models`,
   copy the new `small-models.json` over the old one, commit and push. Then run
   `jetlink models list --refresh` on a server to check.
