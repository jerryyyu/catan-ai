"""Source pins for the isolated CatanRL OpenHex v2 rules build."""

# Each entry binds the upstream file and the locally rewritten file.
RULE_SOURCES = {
    'cppanatron/src/board.cpp': (
        'f61a4087b756933f4307ef4ad7e9ddf754672faf7bbe626cc37acf8386310a46',
        '2657f23ed5e1e45db4dce8c19e38433d2d2a4c12c55ee64ad043cce6ec822cbe',
    ),
    'cppanatron/src/game.cpp': (
        'eebfb6386a7999e6734db27554bc633fbc452fd76b3f2b2659a7fdebfa04a729',
        '9291eb1c00fb374d946c2d65b106072f890e8107fe7f05b8837707a3d217bae1',
    ),
    'cppanatron/src/tracker.cpp': (
        'a5a094b78d9a52adee4bb0a8e96fb601ed03c5ad0f04ee194d1a198d955e7892',
        'a96b377f99558f10c33d7f772043d8f9443763598b25db27bbe8cdb1c6611958',
    ),
    'upstream/catanrl/bridge/openhex.py': (
        'c29f2e5b5b610c0e350d069dc057341ae523eac00c563f303d919d11ea1825a4',
        '5acf1d3f9635e5a2c3c475fd4e2750ea56de1d8966483e29686b8f61a802aa1c',
    ),
}
