import LearningTab from "./Learning";

// Training that belongs to no mission: dataset versions of any missions (still images and video together), trained,
// compared and then put to use in whichever missions the operator chooses. Everything about learning is on this page:
// a mission's own work (freezing its dataset versions) happens here too, in step 1, for the mission chosen there; missions
// have no learning tab of their own. The server keeps this page's rounds and evaluations apart from every mission.
const noop = () => undefined;

export default function TrainingPage({ dataFrom }: { dataFrom?: string }) {
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Training</h1>
          <p>Train and compare vehicle detectors on dataset versions from any missions, then choose where each model is used.</p>
        </div>
      </div>
      <LearningTab missionId="training" job={null} reload={noop} dataFrom={dataFrom} />
    </div>
  );
}
