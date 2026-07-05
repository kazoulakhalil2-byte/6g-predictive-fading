#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/mobility-module.h"
#include "ns3/lte-module.h"

using namespace ns3;

int main(int argc, char *argv[])
{
    CommandLine cmd;
    cmd.Parse(argc, argv);

    Ptr<LteHelper> lteHelper = CreateObject<LteHelper>();

    // 1. DENSE URBAN RF PATH LOSS MODELING
    lteHelper->SetAttribute("PathlossModel", StringValue("ns3::OkumuraHataPropagationLossModel"));
    lteHelper->SetPathlossModelAttribute("Environment", StringValue("Urban"));

    NodeContainer enbNodes;
    enbNodes.Create(1);
    NodeContainer ueNodes;
    ueNodes.Create(3); 

    // Configure Base Station Mobility (Tower Height = 30m)
    MobilityHelper enbMobility;
    enbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    Ptr<ListPositionAllocator> enbPositionAlloc = CreateObject<ListPositionAllocator>();
    enbPositionAlloc->Add(Vector(0.0, 0.0, 30.0)); 
    enbMobility.SetPositionAllocator(enbPositionAlloc);
    enbMobility.Install(enbNodes); 

    // Configure User Equipment Mobility (Pedestrian Height = 1.5m)
    MobilityHelper ueMobility;
    Ptr<ListPositionAllocator> uePositionAlloc = CreateObject<ListPositionAllocator>();
    uePositionAlloc->Add(Vector(5.0, 0.0, 1.5));   
    uePositionAlloc->Add(Vector(30.0, 0.0, 1.5));  
    uePositionAlloc->Add(Vector(40.0, 0.0, 1.5));  
    ueMobility.SetPositionAllocator(uePositionAlloc);
    
    ueMobility.SetMobilityModel("ns3::ConstantVelocityMobilityModel");
    ueMobility.Install(ueNodes);
    
    // User 3 drives away at 45 m/s
    ueNodes.Get(2)->GetObject<ConstantVelocityMobilityModel>()->SetVelocity(Vector(45.0, 0.0, 0.0)); 

    NetDeviceContainer enbDevs = lteHelper->InstallEnbDevice(enbNodes);
    NetDeviceContainer ueDevs = lteHelper->InstallUeDevice(ueNodes);

    lteHelper->Attach(ueDevs, enbDevs.Get(0));

    enum EpsBearer::Qci q = EpsBearer::GBR_CONV_VOICE;
    EpsBearer bearer(q);
    lteHelper->ActivateDataRadioBearer(ueDevs, bearer);

    // 2. Telemetry Tracing
    lteHelper->EnableMacTraces();
    lteHelper->EnableRlcTraces();

    // 3. Extended Window to 40 seconds
    Simulator::Stop(Seconds(40.0));
    Simulator::Run();
    Simulator::Destroy();

    return 0;
}
