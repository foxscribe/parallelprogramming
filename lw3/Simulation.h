#pragma once

#include "Participant.h"

#include <memory>
#include <vector>

class Simulation {
public:
    explicit Simulation(bool quiet);

    void RunSingle();

    void RunParallel();

    void PrintResults(double elapsed) const;

private:
    Bank m_bank;

    bool m_quiet;

    AccountId m_directorAccount;
    AccountId m_fatherAccount;
    AccountId m_sellerAccount;
    AccountId m_factoryAccount;

    std::unique_ptr<Participant> m_director;
    std::unique_ptr<Participant> m_father;
    std::unique_ptr<Participant> m_mother;
    std::unique_ptr<Participant> m_son;
    std::unique_ptr<Participant> m_daughter;
    std::unique_ptr<Participant> m_seller;

    std::vector<Participant *> m_participants;

    void Log(const std::string &message) const;

    Money GetTotalWalletCash() const;

    Money GetTotalAccountBalance() const;
};