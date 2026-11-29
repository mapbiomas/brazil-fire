"""A tiny stand-in for the Earth Engine client that records the expression graph.

Every call returns a new ``Expr`` whose ``str()`` is the call chain, e.g.
``Image('a/b').select(0).gte(1)``. Tests compare these strings with what the
Code Editor scripts do, without credentials or network.
"""


def _fmt(value):
    if isinstance(value, Expr):
        return str(value)
    if callable(value):
        return "<fn>"
    return repr(value)


class Expr:
    def __init__(self, text):
        self._text = text

    def __str__(self):
        return self._text

    __repr__ = __str__

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            if name == "map" and args and callable(args[0]):
                inner = args[0](Expr("img"))
                return Expr(f"{self._text}.map(img => {inner})")
            parts = [_fmt(a) for a in args] + [f"{k}={_fmt(v)}" for k, v in kwargs.items()]
            return Expr(f"{self._text}.{name}({', '.join(parts)})")
        return call


class _Factory:
    def __init__(self, name):
        self._name = name

    def __call__(self, *args, **kwargs):
        parts = [_fmt(a) for a in args] + [f"{k}={_fmt(v)}" for k, v in kwargs.items()]
        return Expr(f"{self._name}({', '.join(parts)})")

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Factory(f"{self._name}.{attr}")


class FakeTask:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.id = f"T{len(FakeEE.started) + 1}"

    def start(self):
        FakeEE.started.append(self)


class _Export:
    class image:
        @staticmethod
        def toAsset(**kwargs):
            return FakeTask(dict(kwargs, kind="image.toAsset"))

    class table:
        @staticmethod
        def toCloudStorage(**kwargs):
            return FakeTask(dict(kwargs, kind="table.toCloudStorage"))

        @staticmethod
        def toDrive(**kwargs):
            return FakeTask(dict(kwargs, kind="table.toDrive"))


class _Batch:
    Export = _Export


class _Data:
    def __init__(self, assets):
        self.assets = assets  # {parent: [ids]}
        self.created = []

    def listAssets(self, params):
        out = []
        for item in self.assets.get(params["parent"], []):
            i, kind = item if isinstance(item, tuple) else (item, "IMAGE")
            out.append({"id": i, "type": kind})
        return {"assets": out}

    def getAsset(self, path):
        if path in getattr(self, "infos", {}):
            return self.infos[path]
        if path in self.assets or any(path == (i[0] if isinstance(i, tuple) else i) for ids in self.assets.values() for i in ids) \
                or path in [c[1] for c in self.created]:
            return {"id": path}
        raise Exception("not found")

    def createAsset(self, value, path):
        self.created.append((value["type"], path))

    # writes used by M9
    def copyAsset(self, src, dest):
        self.created.append(("COPY", dest))
        self.copies = getattr(self, "copies", []) + [(src, dest)]

    def updateAsset(self, path, value, fields):
        self.props = getattr(self, "props", {})
        self.props[path] = value["properties"]

    def deleteAsset(self, path):
        self.deleted = getattr(self, "deleted", []) + [path]
        for ids in self.assets.values():
            for item in list(ids):
                if (item[0] if isinstance(item, tuple) else item) == path:
                    ids.remove(item)
        self.created = [c for c in self.created if c[1] != path]


class FakeEE:
    started = []

    def __init__(self, assets=None):
        FakeEE.started = []
        self.Image = _Factory("Image")
        self.ImageCollection = _Factory("ImageCollection")
        self.FeatureCollection = _Factory("FeatureCollection")
        self.Date = _Factory("Date")
        self.Filter = _Factory("Filter")
        self.Reducer = _Factory("Reducer")
        self.Algorithms = _Factory("Algorithms")
        self.Number = _Factory("Number")
        self.String = _Factory("String")
        self.Dictionary = _Factory("Dictionary")
        self.List = _Factory("List")
        self.Feature = _Factory("Feature")
        self.Geometry = _Factory("Geometry")
        self.batch = _Batch
        self.data = _Data(assets or {})
