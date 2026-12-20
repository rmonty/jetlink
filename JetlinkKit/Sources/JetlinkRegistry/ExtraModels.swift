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
  /// What a server lists when it has neither fetched `SmallModels.url` nor kept a listing.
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

/// The small models a server can fetch and mix, read from comma's own listing
/// of its driving model exports on Hugging Face: every file there has its hash
/// and size, and comma's big models are 700 MB or more, so an ONNX under
/// `sizeLimit` is a small one. A new small model needs no release.
///
/// The server keeps the last listing that parsed in
/// `<cache>/registry/small-models.json` and falls back to `ExtraModel.all`.
public enum SmallModels {
  public static let url = "https://huggingface.co/api/models/commaai/openpilot_driving_models/tree/main?recursive=true"
  public static let timeout: TimeInterval = 15
  /// An ONNX smaller than this many bytes is a small model.
  public static let sizeLimit: Int64 = 200_000_000
  /// More entries than this are dropped, so a bad listing cannot flood the page.
  public static let limit = 50
  /// The small models in the listing, in its order, or nil for one that cannot
  /// be used: not a JSON array, or no small ONNX in it. A file that is not an
  /// ONNX, is a big model, or has no valid hash costs only itself.
  static func parse(_ data: JSON) -> [ExtraModel]? {
    var models: [ExtraModel] = []
    var seen = Set<String>()
    for entry in data.array ?? [] {
      guard entry["type"]?.string == "file", let path = entry["path"]?.string, path.hasSuffix(".onnx"),
        let sha256 = entry["lfs"]?["oid"]?.string, CacheLayout.isSHA256(sha256), !seen.contains(sha256),
        case .int(let size)? = entry["lfs"]?["size"], size > 0, size < sizeLimit
      else { continue }
      seen.insert(sha256)
      let name = ExtraModel.find(sha256: sha256)?.name ?? "comma small model (\(path.prefix(8)))"
      models.append(ExtraModel(name: name, sha256: sha256, size: size, kind: "small"))
      if models.count == limit { break }
    }
    return models.isEmpty ? nil : models
  }
}
