{
  description = "Browser loop for designing a Qwen3-TTS voice and verifying its Base clone, served by gufo";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      forSystems = nixpkgs.lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
      ];
      packageFor =
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        pkgs.stdenvNoCC.mkDerivation {
          pname = "tts-voice-lab";
          version = "0.1.0";
          src = ./.;
          dontBuild = true;
          nativeBuildInputs = [ pkgs.makeWrapper ];
          installPhase = ''
            mkdir -p $out/share/tts-voice-lab $out/bin
            cp $src/voice_lab.py $out/share/tts-voice-lab/
            makeWrapper ${pkgs.python3.interpreter} $out/bin/tts-voice-lab \
              --add-flags "$out/share/tts-voice-lab/voice_lab.py"
          '';
        };
    in
    {
      packages = forSystems (
        system:
        {
          default = packageFor system;
          tests =
            let
              pkgs = nixpkgs.legacyPackages.${system};
            in
            pkgs.runCommand "tts-voice-lab-tests"
              {
                nativeBuildInputs = [ pkgs.python3 ];
                src = ./.;
              }
              ''
                cd $src
                PYTHONDONTWRITEBYTECODE=1 python3 -m py_compile voice_lab.py
                touch $out
          '';
        }
      );
      apps = forSystems (
        system: {
          default = {
            type = "app";
            program = "${self.packages.${system}.default}/bin/tts-voice-lab";
          };
        }
      );
    };
}
