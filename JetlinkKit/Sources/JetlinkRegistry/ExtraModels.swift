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
