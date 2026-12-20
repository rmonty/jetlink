import Foundation
import JetlinkKit
import JetlinkTestSupport
import Testing

@testable import JetlinkRegistry

/// tests/test_registry.py's index section, and what the server keeps of it:
/// the last index that parsed, the catalog payload made of it, and every
/// lookup it answers. The parse itself is held to the Python by
/// ConformanceTests.
struct IndexParseTests {
  private var published: JSON { RegistryFixture.json(RegistryFixture.indexFile) }

  @Test func thePublishedIndexParses() throws {
    let index = try ModelIndex.parse(published)
    #expect(index.models.count == RegistryFixture.listed)
    #expect(index.models.first?.ref == RegistryFixture.newestRef)
    #expect(Set(index.models.map(\.folder)) == ["2026 Deep RL Models", "Master Models"])
    #expect(index.pointer(ref: RegistryFixture.ref) == Pointer(oid: RegistryFixture.oid, size: RegistryFixture.size))
    #expect(index.pointer(ref: ModelIndex.defaultBigModelRef) != nil, "the default model is one the index resolves")
  }

  @Test func aRefIsListedUnderItsONNX() throws {
    let index = try ModelIndex.parse(published)
    #expect(index.pointer(ref: RegistryFixture.unlistedRef)?.oid == RegistryFixture.oid)
    #expect(index.listed(ref: RegistryFixture.unlistedRef)?.ref == RegistryFixture.ref)
    #expect(index.listed(ref: RegistryFixture.ref)?.name == RegistryFixture.name)
    #expect(index.listed(ref: String(repeating: "f", count: 40)) == nil)
  }

  @Test func anUnlistedONNXIsNamedByTheFirstRefTheIndexHasForIt() throws {
    let index = try ModelIndex.parse([
      "schema": 1,
      "refs": [
        String(repeating: "c", count: 40): ["oid": .string(String(repeating: "e", count: 64)), "size": 5],
        String(repeating: "b", count: 40): ["oid": .string(String(repeating: "e", count: 64)), "size": 5],
      ],
      "models": [["ref": .string(RegistryFixture.ref), "oid": .string(RegistryFixture.oid), "size": 9]],
    ])
    #expect(index.ref(oid: String(repeating: "e", count: 64)) == String(repeating: "c", count: 40))
    #expect(index.ref(oid: RegistryFixture.oid) == RegistryFixture.ref)
    #expect(index.ref(oid: String(repeating: "d", count: 64)) == nil)
    #expect(index.size(oid: String(repeating: "e", count: 64)) == 5)
  }

  @Test func anIndexItCannotUseSaysWhy() {
    let cases: [(JSON, String)] = [
      (["models"], "the index is not a JSON object"),
      (["schema": 2, "models": []], "the index is schema 2, not 1"),
      (["schema": "1"], "the index is schema '1', not 1"),
      (["models": []], "the index is schema None, not 1"),
      (["schema": 1, "models": [1, "two"]], "the index lists no model"),
    ]
    for (data, why) in cases {
      #expect(throws: RegistryError.registry(why)) { try ModelIndex.parse(data) }
    }
  }

  @Test func aSchemaPythonCallsOneIsOne() throws {
    let model: JSON = ["ref": .string(RegistryFixture.ref), "oid": .string(RegistryFixture.oid), "size": 9]
    for schema: JSON in [1, .double(1), .bool(true)] {
      #expect(try ModelIndex.parse(["schema": schema, "models": [model]]).models.count == 1)
    }
  }
}

struct IndexPayloadTests {
  @Test func isCachedUntilItGoesStale() async throws {
    let net = MockNet(RegistryFixture.indexRoutes())
    let tmp = try TemporaryDirectory()
    let registry = Registry(layout: tmp.layout, session: net.session)

    let payload = await registry.catalog()
    #expect(payload.models.count == RegistryFixture.listed)
    #expect(payload.error == nil)
    #expect(payload.fetchedAt != nil)
    #expect(payload.defaultRef == "bf3e3631b3f91d92a1020a5e0dd4298b93ff4244")
    #expect(payload.url == ModelIndex.url)

    _ = await registry.catalog()
    #expect(net.count(ModelIndex.url) == 1, "a fresh index must not go to the network")

    _ = await registry.catalog(maxAge: -1)
    #expect(net.count(ModelIndex.url) == 2)

    _ = await registry.catalog(refresh: true)
    #expect(net.count(ModelIndex.url) == 3)
  }

  @Test func everyModelCarriesItsONNXAndFolderInTheIndexsOrder() async throws {
    let tmp = try TemporaryDirectory()
    let payload = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()
    #expect(payload.models.allSatisfy { $0.sha256 != nil && $0.bytes != nil && $0.folder != nil })
    #expect(payload.models.map(\.index) == Array((1...RegistryFixture.listed).reversed()), "newest first, by index")
    let entry = try #require(payload.models.first { $0.ref == RegistryFixture.ref })
    #expect(entry.sha256 == RegistryFixture.oid && entry.bytes == RegistryFixture.size)
    #expect(entry.name == RegistryFixture.name && entry.shortName == "BMV4" && entry.folder == "Master Models")
  }

  @Test func theIndexIsKeptAsServed() async throws {
    let tmp = try TemporaryDirectory()
    _ = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()
    #expect(tmp.names("registry") == ["index.json"])
    #expect(try Data(contentsOf: tmp.layout.indexURL) == RegistryFixture.data(RegistryFixture.indexFile))
    let fetchedAt = try #require(Registry(layout: tmp.layout).cachedCatalog()?.fetchedAt)
    #expect(abs(Date().timeIntervalSince1970 - fetchedAt) < 60, "the file's mtime is when it was fetched")
  }

  @Test func theFilesOfAServerBeforeTheIndexGoOnceOneIsKept() async throws {
    let tmp = try TemporaryDirectory()
    try FileManager.default.createDirectory(at: tmp.layout.registry, withIntermediateDirectories: true)
    for url in tmp.layout.formerRegistryFiles { try Data("{}".utf8).write(to: url) }
    try Data("[]".utf8).write(to: tmp.layout.localModelsURL)
    _ = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()
    #expect(tmp.names("registry") == ["index.json", "local-models.json"], "imports stay")
  }

  @Test func aFailedRefreshKeepsThePreviousIndex() async throws {
    let tmp = try TemporaryDirectory()
    _ = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()

    let payload = await Registry(layout: tmp.layout, session: MockNet().session).catalog(refresh: true)

    #expect(payload.error?.contains(ModelIndex.url) == true)
    #expect(payload.models.count == RegistryFixture.listed)
    #expect(payload.fetchedAt != nil)
  }

  @Test(arguments: [
    (#"{"schema": 2, "models": []}"#, "the index is schema 2, not 1"),
    (#"{"schema": 1, "models": []}"#, "the index lists no model"),
    ("[1, 2]", "the index is not a JSON object"),
  ])
  func anIndexItCannotUseKeepsThePreviousOne(body: String, why: String) async throws {
    let tmp = try TemporaryDirectory()
    _ = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()

    let net = MockNet([ModelIndex.url: .body(Data(body.utf8))])
    let payload = await Registry(layout: tmp.layout, session: net.session).catalog(refresh: true)

    #expect(payload.error == why)
    #expect(payload.models.count == RegistryFixture.listed)
    #expect(try Data(contentsOf: tmp.layout.indexURL) == RegistryFixture.data(RegistryFixture.indexFile), "the kept copy is untouched")
  }

  @Test func aBodyThatIsNotJSONIsANetworkError() async throws {
    let tmp = try TemporaryDirectory()
    let broken = MockNet([ModelIndex.url: .body(Data("<html>".utf8))])
    let payload = await Registry(layout: tmp.layout, session: broken.session).catalog()
    #expect(payload.error?.hasPrefix("\(ModelIndex.url) did not serve JSON") == true)
    #expect(!Files.exists(tmp.layout.indexURL))
  }

  @Test func anEmptyCacheAndNoNetworkIsAnEmptyList() async throws {
    let tmp = try TemporaryDirectory()
    let payload = await Registry(layout: tmp.layout, session: MockNet().session).catalog()
    #expect(payload.models.isEmpty)
    #expect(payload.fetchedAt == nil)
    #expect(payload.error?.isEmpty == false)
  }

  @Test func theCachedCatalogNeverTouchesTheNetwork() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(RegistryFixture.indexRoutes())
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(registry.cachedCatalog() == nil)
    #expect(net.calls.isEmpty)

    let fetched = await registry.catalog()
    let calls = net.calls.count
    #expect(registry.cachedCatalog() == fetched)
    #expect(Registry(layout: tmp.layout).cachedCatalog() == fetched, "the same from disk alone")
    #expect(net.calls.count == calls)

    let empty = Registry.emptyCatalog(error: "offline")
    #expect(empty.models.isEmpty && empty.fetchedAt == nil && empty.error == "offline")
    #expect(empty.url == ModelIndex.url && empty.defaultRef == ModelIndex.defaultBigModelRef)
  }

  @Test func aKeptIndexThatDoesNotParseIsNoIndex() throws {
    let tmp = try TemporaryDirectory()
    let registry = Registry(layout: tmp.layout)
    try Data("not json".utf8).write(to: tmp.layout.indexURL)
    #expect(registry.cachedCatalog() == nil && registry.modelIndex() == nil)
    try RegistryFixture.data(RegistryFixture.indexFile).write(to: tmp.layout.indexURL)
    #expect(registry.cachedCatalog()?.models.count == RegistryFixture.listed, "a file that changed is read again")
  }

  @Test(arguments: [
    (#""f877d7a0ccc3cce943c76e285214c020cd65c899""#, "f877d7a0ccc3cce943c76e285214c020cd65c899"),
    (#""4adbb85742b465108ac579da680bcc633eedb2cc""#, ModelIndex.defaultBigModelRef),  // resolved, not listed
    ("7", ModelIndex.defaultBigModelRef),
    ("null", ModelIndex.defaultBigModelRef),
  ])
  func theDefaultIsTheIndexsOwnWhenItListsIt(named: String, expected: String) async throws {
    let tmp = try TemporaryDirectory()
    let refs = #""4adbb85742b465108ac579da680bcc633eedb2cc": {"oid": "\#(RegistryFixture.oid)", "size": 9}"#
    let model = #"{"ref": "\#(RegistryFixture.ref)", "oid": "\#(RegistryFixture.oid)", "size": 9}"#
    let body = #"{"schema": 1, "default": \#(named), "refs": {\#(refs)}, "models": [\#(model)]}"#
    let payload = await Registry(layout: tmp.layout, session: MockNet([ModelIndex.url: .body(Data(body.utf8))]).session).catalog()
    #expect(payload.error == nil)
    #expect(payload.defaultRef == expected)
  }

  @Test func theEventKeepsItsShapeAndAddsTheFolder() async throws {
    let tmp = try TemporaryDirectory()
    let payload = await Registry(layout: tmp.layout, session: MockNet(RegistryFixture.indexRoutes()).session).catalog()
    let object = ControlEvent.catalog(payload).payload()
    #expect(Set(object.keys) == ["fetched_at", "url", "default_ref", "models"])
    let row = try #require((object["models"] as? [[String: Any]])?.first)
    #expect(Set(row.keys) == ["name", "short_name", "ref", "build_time", "index", "sha256", "bytes", "folder"])
    // a client from before the folder still reads the event, and one with it reads an old server's
    let old = Data(#"{"name": "n", "short_name": "", "ref": "r", "build_time": "", "index": 1}"#.utf8)
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    #expect(try decoder.decode(CatalogModel.self, from: old).folder == nil)
  }
}

struct IndexLookupTests {
  private func registry(_ routes: [String: MockNet.Reply] = RegistryFixture.indexRoutes()) async throws -> (Registry, MockNet, TemporaryDirectory) {
    let tmp = try TemporaryDirectory()
    let net = MockNet(routes)
    let registry = Registry(layout: tmp.layout, session: net.session)
    _ = await registry.catalog()
    return (registry, net, tmp)
  }

  @Test func resolveIsALookup() async throws {
    let (registry, net, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    let calls = net.calls.count
    #expect(try await registry.resolve(ref: RegistryFixture.ref) == Pointer(oid: RegistryFixture.oid, size: RegistryFixture.size))
    #expect(try await registry.resolve(ref: RegistryFixture.unlistedRef) == Pointer(oid: RegistryFixture.oid, size: RegistryFixture.size))
    #expect(net.calls.count == calls, "a ref the index knows touches no network")
  }

  @Test func aRefTheKeptIndexLacksFetchesItOnceAgain() async throws {
    let (registry, net, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    let unknown = String(repeating: "f", count: 40)
    let error = await #expect(throws: RegistryError.self) { try await registry.resolve(ref: unknown) }
    #expect(error?.message == "ffffffffff is not in the model index")
    #expect(net.count(ModelIndex.url) == 2)
  }

  @Test func resolveRefusesSomethingThatIsNotACommit() async throws {
    let (registry, net, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    let error = await #expect(throws: RegistryError.self) { try await registry.resolve(ref: "nothex") }
    #expect(error?.message == "'nothex' is not a 40 character commit")
    #expect(net.count(ModelIndex.url) == 1)
  }

  @Test func namesAndRefsComeFromTheIndex() async throws {
    let (registry, _, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    #expect(registry.name(for: RegistryFixture.oid) == (RegistryFixture.name, RegistryFixture.ref))
    #expect(registry.ref(for: RegistryFixture.oid) == RegistryFixture.ref)
    #expect(registry.size(for: RegistryFixture.oid) == RegistryFixture.size)
    let other = String(repeating: "b", count: 64)
    #expect(registry.name(for: other) == (nil, nil))
    #expect(registry.ref(for: other) == nil && registry.size(for: other) == nil)
    // an ONNX comma published that no ref names is sized all the same
    let loose = "01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a"
    #expect(registry.size(for: loose) != nil && registry.ref(for: loose) == nil)
  }

  @Test func theSmallModelIsSizedWithoutTheIndex() async throws {
    let (registry, _, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    let small = "350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82"
    #expect(registry.size(for: small) == 69_671_018)
    #expect(registry.name(for: small).name == "comma small model (on-device)")
    let pointer = try await registry.pointer(for: small)
    #expect(pointer.oid == small && pointer.size == 69_671_018)
  }

  @Test func anImportTheIndexDoesNotNameKeepsItsOwnName() async throws {
    let (registry, _, tmp) = try await registry()
    let file = tmp.url.appending(path: "mine.onnx")
    try Data("mine".utf8).write(to: file)
    let local = try await registry.importModel(at: file)
    #expect(registry.name(for: local.sha256) == ("mine", nil))
  }

  @Test func aKnownSHA256IsFetchedBySizeFromTheIndex() async throws {
    let tmp = try TemporaryDirectory()
    let registry = Registry(layout: tmp.layout, session: MockNet(RegistryFixture.smallRoutes()).session)
    let path = try await registry.fetch(RegistryFixture.blobSHA)
    #expect(try Data(contentsOf: path) == RegistryFixture.blob)
  }

  @Test func offlineAndUnknownIsANetworkError() async throws {
    let tmp = try TemporaryDirectory()
    let error = await #expect(throws: RegistryError.self) {
      try await Registry(layout: tmp.layout, session: MockNet().session).resolve(ref: RegistryFixture.ref)
    }
    #expect(error?.isNetwork == true)
    #expect(error?.message.hasPrefix("f877d7a0cc is not in the model index, and it could not be fetched again: could not fetch") == true)
  }

  @Test func aSHA256TheIndexDoesNotKnowIsRefused() async throws {
    let (registry, _, tmp) = try await registry()
    defer { withExtendedLifetime(tmp) {} }
    let unknown = await #expect(throws: RegistryError.self) { try await registry.fetch(String(repeating: "b", count: 64)) }
    #expect(unknown?.message == "size for bbbbbbbbbbbbbbbb unknown: it is not in the model index")
    let neither = await #expect(throws: RegistryError.self) { try await registry.fetch("nothex") }
    #expect(neither?.message == "'nothex' is neither a 40 character ref nor a 64 character sha256")
  }
}

/// The small-model list: read from the history of driving_supercombo.onnx in
/// openpilot, kept with a memo of the commits read, and the built-in model
/// when there is none.
struct SmallModelListTests {
  private static let new = String(repeating: "a", count: 40)
  private static let removed = String(repeating: "b", count: 40)
  private static let old = String(repeating: "c", count: 40)
  private static let older = String(repeating: "d", count: 40)
  private static let newHash = String(repeating: "ab", count: 32)
  private static let oldHash = String(repeating: "cd", count: 32)
  private static let bigHash = String(repeating: "ef", count: 32)
  private static let current = SmallModels.paths[0]
  private static let legacy = SmallModels.paths[1]

  private static func commits(_ entries: [(String, String)]) -> MockNet.Reply {
    let list = entries.map { sha, subject in
      #"{"sha":"\#(sha)","commit":{"message":"\#(subject)\n\nbody","author":{"date":"2026-12-0\#(sha.prefix(1) == "a" ? 9 : 1)T00:00:00Z"}}}"#
    }
    return .body(Data("[\(list.joined(separator: ","))]".utf8))
  }

  private static func pointer(_ oid: String, _ size: Int) -> MockNet.Reply {
    .body(Data("version https://git-lfs.github.com/spec/v1\noid sha256:\(oid)\nsize \(size)\n".utf8))
  }

  private static func routes(_ extra: [String: MockNet.Reply] = [:]) -> [String: MockNet.Reply] {
    var routes = RegistryFixture.indexRoutes()
    routes[SmallModels.commitsURL(path: current)] = commits([
      (new, "Scarab Model (model rename) (#39636)"), (removed, "Remove the model (#1)"), (old, "Cheddar Model (#39255)"),
    ])
    routes[SmallModels.commitsURL(path: legacy)] = commits([(older, "Old Model (#7)"), (old, "Cheddar Model (#39255)")])
    routes[SmallModels.pointerURL(commit: new, path: current)] = pointer(newHash, 66_000_000)
    routes[SmallModels.pointerURL(commit: removed, path: current)] = .status(404)
    routes[SmallModels.pointerURL(commit: old, path: current)] = pointer(oldHash, 58_000_000)
    routes[SmallModels.pointerURL(commit: older, path: legacy)] = pointer(bigHash, 766_000_000)
    routes.merge(extra) { _, new in new }
    return routes
  }

  private static func pointerFetches(_ net: MockNet) -> Int {
    net.urls.filter { $0.hasPrefix("https://raw.githubusercontent.com/commaai/") }.count
  }

  private static func github(_ net: MockNet) -> [String] {
    net.urls.filter { $0.hasPrefix("https://api.github.com/") || $0.hasPrefix("https://raw.githubusercontent.com/commaai/") }
  }

  /// Makes a kept file's last walk and back-off old, as time passing would.
  private static func age(_ layout: CacheLayout) throws {
    var file = try #require(Files.readJSON(layout.smallModelsURL).flatMap(\.object))
    file["lastAttempt"] = .int(0)
    if case .int(let until)? = file["backoffUntil"], until > 0 { file["backoffUntil"] = .int(1) }
    try Files.writeJSON(.object(file), to: layout.smallModelsURL)
  }

  @Test func theHistoryIsListedNewestFirstWithCleanNames() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(SmallModelListTests.routes())
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(registry.smallModels() == ExtraModel.all, "the built-in model until a history is kept")

    #expect(await registry.refreshSmallModels() == nil)
    let models = registry.smallModels()
    #expect(models.map(\.name) == ["Scarab Model (model rename)", "Cheddar Model"], "no pull request numbers; the 766 MB export is not small")
    #expect(models.map(\.sha256) == [SmallModelListTests.newHash, SmallModelListTests.oldHash])
    #expect(models.map(\.size) == [66_000_000, 58_000_000])
    #expect(registry.size(for: SmallModelListTests.oldHash) == 58_000_000)
    let kept = try #require(Files.readJSON(tmp.layout.smallModelsURL))
    #expect(kept["schema"] == 1 && kept["models"]?.array?.first?["commit"]?.string == SmallModelListTests.new)
    #expect(kept["commits"]?[SmallModelListTests.removed]?.string == "", "a commit without the file is remembered as such")
    #expect(SmallModels.seconds(kept, "lastAttempt") > 0)
    #expect(net.calls.first { $0.url.hasPrefix("https://api.github.com/") }?.headers["Accept"] == "application/vnd.github+json")
  }

  @Test func onlyAUsersRefreshReadsTheHistory() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(SmallModelListTests.routes())
    let registry = Registry(layout: tmp.layout, session: net.session)
    _ = await registry.catalog()
    _ = await registry.catalog(maxAge: 0)
    #expect(SmallModelListTests.github(net).isEmpty, "connecting, the timer and opening the tab never ask GitHub")
    #expect(registry.smallModels() == ExtraModel.all)

    _ = await registry.catalog(refresh: true)  // Check again
    #expect(registry.smallModels().count == 2)
    let walked = SmallModelListTests.github(net).count
    #expect(walked > 0)
    _ = await registry.catalog(refresh: true)
    #expect(SmallModelListTests.github(net).count == walked, "a second click inside the gap does nothing to GitHub")
  }

  @Test func walksAreAtLeastTenMinutesApartAndReadEachCommitOnce() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(SmallModelListTests.routes())
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(await registry.refreshSmallModels() == nil)
    let first = SmallModelListTests.github(net).count
    #expect(first == 6, "two lists, then new, removed, old, older once each")

    #expect(await registry.refreshSmallModels() == nil, "too soon is not an error")
    #expect(SmallModelListTests.github(net).count == first)

    try SmallModelListTests.age(tmp.layout)
    #expect(await registry.refreshSmallModels() == nil)
    #expect(SmallModelListTests.github(net).count == first + 2, "only the two commit lists: every pointer is remembered")
    #expect(registry.smallModels().count == 2)
  }

  @Test func aFailedWalkAlsoStartsTheGap() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(SmallModelListTests.routes([SmallModels.commitsURL(path: SmallModels.paths[0]): .failure]))
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(await registry.refreshSmallModels() != nil)
    let first = SmallModelListTests.github(net).count
    #expect(await registry.refreshSmallModels() == nil)
    #expect(SmallModelListTests.github(net).count == first)
    #expect(registry.smallModels() == ExtraModel.all)
  }

  @Test func theStatusTellsWhenAndWhyAfterAUserRefresh() async throws {
    let tmp = try TemporaryDirectory()
    let failing = SmallModelListTests.routes([SmallModels.commitsURL(path: SmallModels.paths[0]): .failure])
    let net = MockNet(RegistryFixture.indexRoutes().merging(failing) { _, new in new })
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(registry.smallStatus().checked == 0)
    #expect(registry.smallStatus().error == nil)
    _ = await registry.catalog(refresh: true)
    let status = registry.smallStatus()
    #expect(status.checked > Int64(Date().timeIntervalSince1970) - 60)
    #expect(status.error?.contains("GitHub") == true)
  }

  @Test func aRateLimitBacksOffForAnHour() async throws {
    for status in [403, 429] {
      let tmp = try TemporaryDirectory()
      let net = MockNet(SmallModelListTests.routes([SmallModels.commitsURL(path: SmallModels.paths[1]): .status(status)]))
      let registry = Registry(layout: tmp.layout, session: net.session)
      let why = await registry.refreshSmallModels()
      #expect(why?.contains("\(status)") == true)
      let kept = try #require(Files.readJSON(tmp.layout.smallModelsURL))
      let until = SmallModels.seconds(kept, "backoffUntil")
      let now = Int64(Date().timeIntervalSince1970)
      #expect(until > now + 3500 && until <= now + 3600, "\(status)")
      #expect(registry.smallModels() == ExtraModel.all)

      // the ten minutes pass, the hour has not: still not asked, also by a new process
      var file = try #require(kept.object)
      file["lastAttempt"] = .int(0)
      try Files.writeJSON(.object(file), to: tmp.layout.smallModelsURL)
      let count = SmallModelListTests.github(net).count
      #expect(await Registry(layout: tmp.layout, session: net.session).refreshSmallModels() != nil)
      #expect(SmallModelListTests.github(net).count == count, "backed off")

      try SmallModelListTests.age(tmp.layout)
      net[SmallModels.commitsURL(path: SmallModels.paths[1])] = SmallModelListTests.routes()[SmallModels.commitsURL(path: SmallModels.paths[1])]
      #expect(await registry.refreshSmallModels() == nil)
      #expect(registry.smallModels().count == 2, "asked again once the hour is over")
    }
  }

  @Test func aRateLimitOnAPointerStopsTheWalk() async throws {
    let tmp = try TemporaryDirectory()
    let net = MockNet(SmallModelListTests.routes([SmallModels.pointerURL(commit: SmallModelListTests.new, path: SmallModels.paths[0]): .status(429)]))
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(await registry.refreshSmallModels() != nil)
    #expect(SmallModelListTests.github(net).count == 3, "two lists and the one pointer that was refused")
    #expect(SmallModels.seconds(Files.readJSON(tmp.layout.smallModelsURL), "backoffUntil") > Int64(Date().timeIntervalSince1970))
  }

  @Test func aWalkIsAtMostTwentyFiveRequests() async throws {
    func sha(_ i: Int) -> String { String(format: "%040x", i + 1) }
    var routes = RegistryFixture.indexRoutes()
    let all = (0..<40).map { (sha($0), "Model \($0) (#\($0))") }
    routes[SmallModels.commitsURL(path: SmallModels.paths[0])] = SmallModelListTests.commits(all)
    routes[SmallModels.commitsURL(path: SmallModels.paths[1])] = SmallModelListTests.commits([])
    for i in 0..<40 {
      routes[SmallModels.pointerURL(commit: sha(i), path: SmallModels.paths[0])] = SmallModelListTests.pointer(String(format: "%064x", i + 1), 50_000_000)
    }
    let tmp = try TemporaryDirectory()
    let net = MockNet(routes)
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(await registry.refreshSmallModels() == nil)
    #expect(SmallModelListTests.github(net).count == 25, "two lists and 23 pointers")
    #expect(registry.smallModels().count == 20, "no more than twenty are listed")

    try SmallModelListTests.age(tmp.layout)
    #expect(await registry.refreshSmallModels() == nil)
    #expect(SmallModelListTests.github(net).count == 25 + 2 + 17, "the next walk reads only the commits left")
  }

  @Test func offlineAndJunkKeepTheLastList() async throws {
    let tmp = try TemporaryDirectory()
    _ = await Registry(layout: tmp.layout, session: MockNet(SmallModelListTests.routes()).session).refreshSmallModels()
    let models = try #require(Files.readJSON(tmp.layout.smallModelsURL)?["models"])

    let offline = Registry(layout: tmp.layout, session: MockNet().session)
    try SmallModelListTests.age(tmp.layout)
    #expect(await offline.refreshSmallModels() != nil, "it says why")
    #expect(offline.smallModels().count == 2, "offline keeps the last list")

    for reply: MockNet.Reply in [.body(Data("<html>".utf8)), .body(Data(#"{"message":"rate limit"}"#.utf8))] {
      try SmallModelListTests.age(tmp.layout)
      let net = MockNet(SmallModelListTests.routes([SmallModels.commitsURL(path: SmallModels.paths[0]): reply]))
      #expect(await Registry(layout: tmp.layout, session: net.session).refreshSmallModels() != nil)
      #expect(Files.readJSON(tmp.layout.smallModelsURL)?["models"] == models, "a response that is not a commit list is ignored")
    }
  }

  @Test func aPartialReadDoesNotDropWhatWasListed() async throws {
    let tmp = try TemporaryDirectory()
    _ = await Registry(layout: tmp.layout, session: MockNet(SmallModelListTests.routes()).session).refreshSmallModels()
    // the newest pointer fails this time; its commit was never remembered
    var file = try #require(Files.readJSON(tmp.layout.smallModelsURL)?.object)
    var memo = try #require(file["commits"]?.object)
    memo[SmallModelListTests.new] = nil
    file["commits"] = .object(memo)
    file["models"] = .array(Array((file["models"]?.array ?? []).dropFirst()))
    try Files.writeJSON(.object(file), to: tmp.layout.smallModelsURL)
    try SmallModelListTests.age(tmp.layout)
    let net = MockNet(SmallModelListTests.routes([SmallModels.pointerURL(commit: SmallModelListTests.new, path: SmallModels.paths[0]): .failure]))
    let registry = Registry(layout: tmp.layout, session: net.session)
    #expect(registry.smallModels().count == 1)
    _ = await registry.refreshSmallModels()
    #expect(registry.smallModels().map(\.name) == ["Cheddar Model"], "the partial read has one model too, so the kept list stands")
  }

  @Test func namesLoseOnlyATrailingPullRequestNumber() {
    #expect(SmallModels.cleanName("Scarab Model (model rename) (#39636)") == "Scarab Model (model rename)")
    #expect(SmallModels.cleanName("  Cheddar Model (#39255) ") == "Cheddar Model")
    #expect(SmallModels.cleanName("Smoked Cheddar Model (#39443)") == "Smoked Cheddar Model")
    #expect(SmallModels.cleanName("Model (model rename)") == "Model (model rename)")
    #expect(SmallModels.cleanName("Model (#abc)") == "Model (#abc)")
    #expect(SmallModels.cleanName("Model (#)") == "Model (#)")
  }

  @Test func aKeptFileIsParsedEntryByEntry() throws {
    func parse(_ text: String) throws -> [ExtraModel]? { SmallModels.parse(try JSON.parse(Data(text.utf8))) }
    let good = #"{"name":"A","sha256":"\#(SmallModelListTests.newHash)","size":7}"#
    let models = try #require(
      try parse(
        #"""
        {"schema":1,"models":[\#(good),\#(good),
        {"name":"B","sha256":"\#(SmallModelListTests.oldHash)","size":766000000},
        {"name":"","sha256":"\#(SmallModelListTests.oldHash)","size":7},
        {"name":"C","sha256":"abc","size":7}, 5]}
        """#))
    #expect(models.map(\.name) == ["A"], "duplicates, big models and malformed entries are dropped")
    #expect(try parse(#"{"schema":2,"models":[\#(good)]}"#) == nil)
    #expect(try parse(#"{"models":[\#(good)]}"#) == nil)
    #expect(try parse(#"{"schema":1,"models":[]}"#) == nil)
    #expect(try parse("[]") == nil)
  }

  @Test func theBuiltInModelIsTheCheddarExport() {
    #expect(ExtraModel.all.map(\.sha256) == ["350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82"])
    #expect(SmallModels.parsePointer("version x\noid sha256:\(SmallModelListTests.newHash)\nsize 5\n")?.size == 5)
    #expect(SmallModels.parsePointer("<html>") == nil)
  }
}
