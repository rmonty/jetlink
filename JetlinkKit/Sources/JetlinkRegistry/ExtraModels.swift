import Foundation

/// A model the model index does not list, known by hash and size alone, so it
/// can be fetched from comma's LFS servers like any other.
public struct ExtraModel: Sendable, Equatable {
  public let name: String
  public let sha256: String
  public let size: Int64
  /// "small": comma's own on-device model. It is mixed with a big model, never driven on its own.
  public let kind: String

  /// comma's small on-device model, the "Cheddar" export of driving_supercombo.onnx.
  /// What a server lists when it has neither fetched the history nor kept it.
  public static let all: [ExtraModel] = [
    ExtraModel(
      name: "comma small model (on-device)",
      sha256: "350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82",
      size: 69_671_018, kind: "small")
  ]

  public static func find(sha256: String) -> ExtraModel? {
    all.first { $0.sha256 == sha256 }
  }
}

/// The small models a server can fetch and mix: the history of
/// `driving_supercombo.onnx` in comma's openpilot repository on GitHub. The file
/// is an LFS pointer, so each commit that changed it names a model by the
/// pointer's sha256 and size, and the commit subject ("Scarab Model (#39636)")
/// names the model. A new small model needs no release.
///
/// The server keeps what it learned in `<cache>/registry/small-models.json`
/// (`{"schema":1,"models":[...],"commits":{...}}`) and falls back to
/// `ExtraModel.all`.
public enum SmallModels {
  /// The two paths the file has lived at, newest layout first.
  public static let paths = [
    "openpilot/selfdrive/modeld/models/driving_supercombo.onnx",
    "selfdrive/modeld/models/driving_supercombo.onnx",
  ]
  public static let timeout: TimeInterval = 15
  /// An ONNX smaller than this many bytes is a small model.
  public static let sizeLimit: Int64 = 200_000_000
  /// More models than this are dropped, so a long history cannot flood the page.
  public static let limit = 20
  /// Commits read from each path's history.
  public static let commitLimit = 100
  /// GitHub requests in one walk: the two commit lists and the pointers; the
  /// rest wait for the next walk.
  public static let requestLimit = 25
  /// The least time between walks, so clicking cannot use up GitHub's 60 an hour.
  public static let minimumGap: Int64 = 600
  /// How long to leave GitHub alone after it answers 403 or 429.
  public static let backoff: Int64 = 3600
  /// GitHub's API wants an Accept header and refuses a request with no user agent.
  static let headers = ["Accept": "application/vnd.github+json", "User-Agent": "jetlink"]

  /// The commits that changed `path`, newest first (GitHub's order).
  public static func commitsURL(path: String) -> String {
    "https://api.github.com/repos/commaai/openpilot/commits?path=\(path)&per_page=\(commitLimit)"
  }

  /// The file at a commit, which for an LFS file is its pointer.
  public static func pointerURL(commit: String, path: String) -> String {
    "https://raw.githubusercontent.com/commaai/openpilot/\(commit)/\(path)"
  }

  struct Commit: Equatable {
    let sha: String
    let name: String
    let date: String
    /// The paths whose history lists it, in `paths` order: a commit that moved
    /// the file is in both, and holds the file at only one.
    var paths: [String] = []
  }

  /// A commit list as GitHub serves it. Entries without a 40-hex sha or a
  /// subject are dropped; nil when it is not an array.
  static func parseCommits(_ data: JSON) -> [Commit]? {
    guard let entries = data.array else { return nil }
    return entries.compactMap { entry in
      guard let sha = entry["sha"]?.string, sha.count == 40, sha.allSatisfy(\.isHexDigit),
        let message = entry["commit"]?["message"]?.string
      else { return nil }
      let name = cleanName(String(message.split(separator: "\n", omittingEmptySubsequences: false).first ?? ""))
      guard !name.isEmpty else { return nil }
      return Commit(sha: sha, name: name, date: entry["commit"]?["author"]?["date"]?.string ?? "")
    }
  }

  /// A commit subject without its pull request number: "Scarab Model (model
  /// rename) (#39636)" is "Scarab Model (model rename)".
  static func cleanName(_ subject: String) -> String {
    var name = subject.trimmingCharacters(in: .whitespaces)
    if name.hasSuffix(")"), let open = name.range(of: " (#", options: .backwards) {
      let digits = name[open.upperBound..<name.index(before: name.endIndex)]
      if !digits.isEmpty, digits.allSatisfy(\.isASCII), digits.allSatisfy(\.isNumber) {
        name = String(name[..<open.lowerBound]).trimmingCharacters(in: .whitespaces)
      }
    }
    return name
  }

  /// The oid and size an LFS pointer names, or nil for any other text.
  static func parsePointer(_ text: String) -> (oid: String, size: Int64)? {
    var oid: String?
    var size: Int64?
    for line in text.split(whereSeparator: \.isNewline) {
      if line.hasPrefix("oid sha256:") { oid = String(line.dropFirst("oid sha256:".count)) }
      if line.hasPrefix("size ") { size = Int64(line.dropFirst("size ".count)) }
    }
    guard let oid, CacheLayout.isSHA256(oid), let size, size > 0 else { return nil }
    return (oid, size)
  }

  /// A memo value: "<oid>:<size>" for a commit holding a pointer, "" for one
  /// without (the file was removed or moved there).
  static func memo(_ pointer: (oid: String, size: Int64)?) -> String {
    pointer.map { "\($0.oid):\($0.size)" } ?? ""
  }

  static func pointer(memo: String) -> (oid: String, size: Int64)? {
    let parts = memo.split(separator: ":")
    guard parts.count == 2, let size = Int64(parts[1]), size > 0, CacheLayout.isSHA256(String(parts[0])) else { return nil }
    return (String(parts[0]), size)
  }

  /// The models of a commit list, newest first: the first commit seen with an
  /// oid names it, and an ONNX over `sizeLimit` is a big model, not listed.
  /// `pointers` has each commit's pointer; a commit not in it is skipped.
  static func models(commits: [Commit], pointers: [String: (oid: String, size: Int64)]) -> [[String: JSON]] {
    var out: [[String: JSON]] = []
    var seen = Set<String>()
    for commit in commits {
      guard let pointer = pointers[commit.sha], pointer.size < sizeLimit, !seen.contains(pointer.oid) else { continue }
      seen.insert(pointer.oid)
      out.append([
        "name": .string(commit.name), "sha256": .string(pointer.oid), "size": .int(pointer.size),
        "commit": .string(commit.sha), "date": .string(commit.date),
      ])
      if out.count == limit { break }
    }
    return out
  }

  /// The kept file: models, the commit memo, and when GitHub was last tried
  /// for and may be asked again.
  static func file(models: [[String: JSON]], memo: [String: String], lastAttempt: Int64, backoffUntil: Int64) -> JSON {
    var commits = JSONObject()
    for key in memo.keys.sorted() { commits[key] = .string(memo[key] ?? "") }
    return .object(
      JSONObject([
        ("schema", .int(1)),
        ("models", .array(models.map { model in .object(JSONObject(["name", "sha256", "size", "commit", "date"].map { ($0, model[$0] ?? .null) })) })),
        ("commits", .object(commits)),
        ("lastAttempt", .int(lastAttempt)),
        ("backoffUntil", .int(backoffUntil)),
      ]))
  }

  /// The commit memo of a kept file; empty for one without it.
  static func memo(_ data: JSON?) -> [String: String] {
    var memo: [String: String] = [:]
    for (sha, value) in data?["commits"]?.object ?? JSONObject() {
      if let text = value.string, text.isEmpty || pointer(memo: text) != nil { memo[sha] = text }
    }
    return memo
  }

  /// A kept file's seconds field, 0 when missing or not a number.
  static func seconds(_ data: JSON?, _ key: String) -> Int64 {
    if case .int(let value)? = data?[key] { return value }
    return 0
  }

  /// The model entries of a kept file as they are, for writing back.
  static func entries(_ data: JSON?) -> [[String: JSON]] {
    (data?["models"]?.array ?? []).compactMap { entry in
      guard let object = entry.object else { return nil }
      return Dictionary(uniqueKeysWithValues: object.map { ($0.key, $0.value) })
    }
  }

  /// The small models in a kept file, in its order, or nil for one that cannot
  /// be used: not our schema 1, or no usable model in it. An entry with no
  /// name, no valid hash, or a size that is not a small model's costs only itself.
  static func parse(_ data: JSON) -> [ExtraModel]? {
    guard case .int(1)? = data["schema"], let entries = data["models"]?.array else { return nil }
    var models: [ExtraModel] = []
    var seen = Set<String>()
    for entry in entries {
      guard let name = entry["name"]?.string, !name.isEmpty,
        let sha256 = entry["sha256"]?.string, CacheLayout.isSHA256(sha256), !seen.contains(sha256),
        case .int(let size)? = entry["size"], size > 0, size < sizeLimit
      else { continue }
      seen.insert(sha256)
      models.append(ExtraModel(name: name, sha256: sha256, size: size, kind: "small"))
      if models.count == limit { break }
    }
    return models.isEmpty ? nil : models
  }
}
