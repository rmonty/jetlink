<a id="models-and-the-model-cli"></a>

# Choose and prepare models

Pick a model on either end: **Settings > Models > Big Model** on the comma,
or **Models** on the Jetson's web page, the Mac app or the phone apps. The
newest pick wins on both. A model picked on the Jetson drives without being
picked on the comma too, and the comma's list shows it after the next
connection. Start with the default.

Only the Jetson needs the model. Parked with the Jetson on, it downloads the
model itself and prepares it, about 3 minutes. Otherwise the comma downloads
it, parked or driving, and hands it over the next time the Jetson is on while
parked (or during a drive, while no big model is driving yet). The comma
downloads over Wi-Fi when it has it and over cellular when it does not, and
moves to Wi-Fi once it comes up. It downloads in pieces over several
connections, keeps the pieces it finished when the network drops, and starts
again as soon as the network changes.
Until a newly picked model is ready,
the model the device already has loaded drives (on a phone or Mac, the one
picked in the app), else the last one it prepared; with none, the small model
does. See [when it switches](using-jetlink.md#what-to-expect-when-driving).

If the Jetson only has power while the car is on, prepare a new model by
starting the car, forcing offroad, and waiting for the Big Model panel to say
it is ready.

The list is jetlink's model index
([zoompilot/jetlink-model-index](https://github.com/zoompilot/jetlink-model-index)),
refreshed hourly, so new models appear without a Jetlink update. If the list
is empty, use **Refresh Model List**. On Jetson, the 766 MB models
leave more time in the 50 ms frame budget than the 1.7 GB Lebowski.

**Preview Models** are comma models that are not merged into openpilot yet.
comma may still change or withdraw one. When a preview leaves the list, a comma
that had picked it goes back to the default.

## Pick on the Jetson or in the app

Picking here downloads on the server's own connection and prepares the model
before the comma connects. The comma takes the pick at its next connection.

On a Jetson, open the web page's **Models**, choose a model and **Download and
prepare** (or **Prepare it** for one already downloaded).
On Mac, open **Models**, click **Use Model**, and wait for **In Use**.
On iPhone, iPad, or Android, open **Models** and tap **Get**. Keep the iPhone
app open until it finishes.

### On a Jetson or an installed PC

List the models, then fetch one by its full 40-character `ref` from the JSON
(plain `list` shortens refs):

```bash
jetlink models list --json
jetlink models fetch <ref>
```

To prepare it too, stop the server first, with any connected comma offroad:

```bash
jetlink stop
jetlink models prepare <ref>
jetlink start
```

**Do not prepare a model in a separate process while the server uses the same
cache.** Concurrent builds are unsupported and can exhaust memory;
`jetlink models prepare` refuses while the service runs. The apps prepare
through their running server, so they need no stop and start.

<a id="from-a-source-install"></a>

### From a checkout

The same commands on a built `jetlink-server`: `jetlink-server models list
--json`, `jetlink-server models fetch <ref>`, `jetlink-server models prepare
<ref>`. Stop any server using that cache before `prepare`.

## Downloads, prepared engines, and disk space

- A download is the ONNX model, most about 766 MB.
- A prepared engine is built for your backend and device. Jetlink keeps both.
- A runtime update may prepare again; the download is kept.
- On a Mac, allow about 3 GB per model with the default backend.

| Installation | Default cache folder |
| --- | --- |
| Jetson installer | `/mnt/data/jetlink` |
| PC installer | `/var/lib/jetlink` |
| Mac app | `~/Library/Application Support/Jetlink/cache` |
| `jetlink-server` on a Mac | `~/Library/Caches/jetlink` |
| `jetlink-server` on Linux | `/mnt/data/jetlink` on a Jetson, else `/var/lib/jetlink` as root, else `~/.cache/jetlink` |

- Mac app: choose a cache folder in Settings.
- `jetlink-server`: `JETLINK_CACHE` or `--cache DIR`
  ([the rule](installation-reference.md#cache-folder-and-environment)).
- The installer's `jetlink models` uses the server's cache.

Disk use: `jetlink models inventory` (installer), `jetlink-server models
inventory`, or **Models** in the apps.

## Large and small models

The web page's Models tab has two sections. **Large models** are the ones that
drive: what is on this computer, and the library of every model the model index
lists, in a folder for each of the index's folders (closed, except the folder
of the model in use). **Small models (for mixing)** are comma's on-device
models. They cannot be prepared or driven here; they exist to be mixed with a
large model.

The small models are the history of `driving_supercombo.onnx` in
`commaai/openpilot` on GitHub: an LFS file whose every commit names a model by
its SHA-256 and size, and whose commit subject ("Scarab Model (model rename)")
names it, without the pull request number. An export of 200 MB or more is a
large model and is not listed. The newest 20 are listed, and a new one needs no
release.

The small list is read from GitHub only when you click **Check for new small models** (or **Check again** in the Library card) on the Models tab, or run
`jetlink models list --refresh`, at most once every 10 minutes. Connecting, the
timer and opening the tab never ask GitHub. Each walk is two commit lists and
the pointer of each commit not read before, at most 25 requests (the rest
follow on the next walk). GitHub allows 60 requests an hour per address, so if
it answers 403 or 429 the server stops at once and leaves it alone for an
hour, also after a restart. The list kept in the cache
(`registry/small-models.json`, with what was read of each commit and when it
was last tried) is replaced only by a walk that read the commit lists, so a
failed or partial one changes nothing; offline works from that copy. With none
kept the server lists the one model built in, comma's small model.

## Mix two models

On the web page's Models tab, **Mix two models** builds a model that steers like
one downloaded model and uses the gas and brake of another. Either can be
comma's small on-device model (listed under Small models; download
it there, or `jetlink models fetch 350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82`),
mixed with a big one. A small model cannot be prepared or driven on its own.
Pick both, name it,
and press Build; it takes a minute or two, only while parked, and the result
appears in the list like an imported model. Mixed models are experimental and
are never selected automatically: pick one yourself and prepare it.

Mixing needs python3 with the `onnx` and `numpy` packages on the computer
running the server (`pip install onnx`; the installer does not add them). From a
terminal: `jetlink models mix --lat SHA256 --long SHA256 [--name NAME]`. The
server finds `mixmodels.py` in `share/jetlink/` beside its `bin/` folder, or
at the path in `JETLINK_MIXMODELS`.

## Commands

Listing, fetching, importing, preparing and deleting models:
[model command reference](model-cli.md#commands).

<a id="model-identifiers-and-storage"></a>
<a id="the-protocol"></a>
<a id="list"></a>
<a id="resolve"></a>
<a id="fetch"></a>
<a id="import"></a>
<a id="inventory"></a>
<a id="rm"></a>
<a id="prepare"></a>
<a id="exit-codes"></a>
<a id="starting-a-server-with-a-control-socket"></a>
<a id="on-connect"></a>
<a id="example"></a>
<a id="events"></a>
<a id="commands-1"></a>
