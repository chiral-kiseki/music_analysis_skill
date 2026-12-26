import React from "react";
import { Composition } from "remotion";
import { MusicBreakdown } from "./compositions/MusicBreakdown";
import { DEMO_PROJECT } from "./data/demoProject";
import type { BreakdownRenderProps } from "./types/project";

const calcMeta = ({ props }: { props: BreakdownRenderProps }) => {
  const { meta } = props.project;
  return {
    durationInFrames: Math.max(1, Math.round(meta.durationSec * meta.fps)),
    fps: meta.fps,
    width: meta.width,
    height: meta.height,
  };
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="MusicBreakdown-Preview"
        component={MusicBreakdown}
        calculateMetadata={calcMeta}
        defaultProps={{
          project: DEMO_PROJECT,
          renderMode: "preview",
          letterboxMode: "solid-bars",
          enableAudio: true,
          showFooterBar: true,
          showSectionCard: true,
          showLyrics: true,
          showCommentary: true,
        }}
      />

      <Composition
        id="MusicBreakdown-Alpha"
        component={MusicBreakdown}
        calculateMetadata={calcMeta}
        defaultProps={{
          project: DEMO_PROJECT,
          renderMode: "alpha",
          letterboxMode: "solid-bars",
          enableAudio: false,
          showFooterBar: true,
          showSectionCard: true,
          showLyrics: true,
          showCommentary: true,
        }}
      />

      <Composition
        id="MusicBreakdown-GreenScreen"
        component={MusicBreakdown}
        calculateMetadata={calcMeta}
        defaultProps={{
          project: DEMO_PROJECT,
          renderMode: "greenscreen",
          letterboxMode: "transparent-bars",
          enableAudio: false,
          showFooterBar: true,
          showSectionCard: true,
          showLyrics: true,
          showCommentary: true,
        }}
      />
    </>
  );
};
