import Foundation

/// A model the model index does not list, known by hash and size alone, so it
/// can be fetched from comma's LFS servers like any other.
public struct ExtraModel: Sendable, Equatable {
  public let name: String
  public let sha256: String
  public let size: Int64
  /// "small": comma's own on-device model. It is mixed with a big model, never driven on its own.
  public let kind: String

  /// comma's small on-device model, from commaai/openpilot_driving_models
  /// (26ada517-d522-4c97-b358-c91c34bf40b1/16384/big_driving_supercombo.onnx).
  /// What a server lists when it has neither fetched `SmallModels.url` nor kept a copy.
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

/// The small models a server can fetch and mix: a list kept in the jetlink
/// repo (the `small-models` branch), so one is added without a new release.
///
///     {"schema": 1, "models": [{"name", "sha256", "size", "source", "note"}]}
///
/// Only `name`, `sha256` and `size` are read; `source` and `note` are for
/// people. The server keeps the last list that parsed in
/// `<cache>/registry/small-models.json` and falls back to `ExtraModel.all`.
public enum SmallModels {
  public static let url = "https://raw.githubusercontent.com/rmonty/jetlink/small-models/small-models.json"
  /// The list's own version: another one describes fields we would misread.
  public static let schema = 1
  public static let timeout: TimeInterval = 10
  /// More entries than this are dropped, so a bad list cannot flood the page.
  public static let limit = 50

  /// The listed models, in order, or nil for a list that cannot be used: not a
  /// JSON object, another schema, or no valid entry. An entry that is
  /// malformed (name, 64 hex sha256, size above zero) costs that entry only.
  static func parse(_ data: JSON) -> [ExtraModel]? {
    guard let object = data.object, case .int(let version)? = object["schema"], version == Int64(schema) else {
      return nil
    }
    var models: [ExtraModel] = []
    var seen = Set<String>()
    for entry in object["models"]?.array ?? [] {
      guard let name = entry["name"]?.string?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty,
        let sha256 = entry["sha256"]?.string, CacheLayout.isSHA256(sha256), !seen.contains(sha256),
        case .int(let size)? = entry["size"], size > 0
      else { continue }
      seen.insert(sha256)
      models.append(ExtraModel(name: name, sha256: sha256, size: size, kind: "small"))
      if models.count == limit { break }
    }
    return models.isEmpty ? nil : models
  }
}
