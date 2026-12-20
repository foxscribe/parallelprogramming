#pragma once

#include "Bank.h"
#include "Wallet.h"

#include <string>

class Participant {
public:
    Participant(std::string name, Bank &bank, AccountId account, Money initialCash = 0);

    virtual ~Participant() = default;

    const std::string &GetName() const;

    AccountId GetAccount() const;

    Wallet &GetWallet();

    Money GetWalletBalance() const;

    virtual void TakeTurn() = 0;

protected:
    std::string m_name;
    Bank &m_bank;
    AccountId m_account;
    Wallet m_wallet;
};